import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.utils.data as data_utl

import collections
from concurrent.futures import ThreadPoolExecutor
import threading
import copy

def _find_project_root():
    """自动查找项目根目录"""
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "processed").exists():
            return parent
    return Path(__file__).resolve().parents[3]

PROJECT_ROOT = _find_project_root()

class CSLTDataset(data_utl.Dataset):
    """
    用于连续手语识别与翻译 (CSLT) 的 Dataset。
    
    返回每个视频的变长多流特征 [Joint, Bone, Motion] 及其对应的教师模型监督信号
    与文本标签。该 Dataset 必须配合 `cslt_collate_fn` 一起使用以实现变长 Batch 级的 Padding。
    """
    def __init__(self, 
                 global_index_path="data/csl_daily/vocabularies/global_index.json", 
                 subset="train", 
                 in_channels=3,
                 cache_limit=2048,
                 num_prefetch_threads=4,
                 teacher_features_dir=None,
                 teacher_logits_dir=None,
                 hand_teacher_logits_dir=None,
                 skeleton_dir=None,
                 hand42_skeleton_dir=None,
                 expected_num_points=None,
                 load_teacher=True,
                 load_teacher_features=None,
                 load_teacher_logits=None,
                 load_hand_teacher_logits=False,
                 teacher_num_classes=2001,
                 teacher_feature_dim=1024,
                 allow_conditional_frame_teacher=False,
                 transform=None,
                 sequence_candidates=None,
                 **kwargs):
        super().__init__()
        
        # 路径解析
        if not os.path.isabs(global_index_path):
            self.global_index_path = PROJECT_ROOT / global_index_path
        else:
            self.global_index_path = Path(global_index_path)
            
        if not self.global_index_path.exists():
            raise FileNotFoundError(f"未找到全局数据索引文件: {self.global_index_path}")
            
        with open(self.global_index_path, 'r', encoding='utf-8') as f:
            self.global_index = json.load(f)
            
        # 根据子集（train / dev / test）筛选样本
        self.sample_ids = [vid for vid, meta in self.global_index.items() if meta.get('subset') == subset]
        self.subset = subset
        self.in_channels = in_channels
        self.load_teacher = bool(load_teacher)
        self.load_teacher_features = (
            self.load_teacher
            if load_teacher_features is None
            else bool(load_teacher_features)
        )
        self.load_teacher_logits = (
            self.load_teacher
            if load_teacher_logits is None
            else bool(load_teacher_logits)
        )
        self.load_hand_teacher_logits = bool(load_hand_teacher_logits)
        self.teacher_num_classes = int(teacher_num_classes)
        if self.teacher_num_classes <= 0:
            raise ValueError("teacher_num_classes must be positive")
        self.teacher_feature_dim = int(teacher_feature_dim)
        if self.teacher_feature_dim <= 0:
            raise ValueError("teacher_feature_dim must be positive")
        self.allow_conditional_frame_teacher = bool(allow_conditional_frame_teacher)
        self.transform = transform
        self.sequence_candidates = sequence_candidates
        if sequence_candidates is not None:
            if subset != "train":
                raise ValueError("sequence candidates are only allowed on the train subset")
            if not self.allow_conditional_frame_teacher and any((self.load_teacher_features, self.load_teacher_logits, self.load_hand_teacher_logits)):
                raise ValueError("sequence candidates cannot be combined with frame teacher supervision")
            if set(sequence_candidates) != set(self.sample_ids):
                raise ValueError("sequence candidate coverage must match the train subset exactly")
            for vid in self.sample_ids:
                if sequence_candidates[vid].get('reference_ids') != self.global_index[vid]['gloss_ids']:
                    raise ValueError(f"sequence candidate reference mismatch for {vid}")
        if transform is not None and subset != "train":
            raise ValueError("skeleton transforms are only allowed on the train subset")
        if not self.allow_conditional_frame_teacher and getattr(transform, "changes_time", False) and any((
            self.load_teacher_features, self.load_teacher_logits, self.load_hand_teacher_logits
        )):
            raise ValueError("temporal augmentation is incompatible with cached teacher supervision")
        self.teacher_features_dir = (
            Path(teacher_features_dir).resolve() if teacher_features_dir else None
        )
        self.teacher_logits_dir = (
            Path(teacher_logits_dir).resolve() if teacher_logits_dir else None
        )
        self.hand_teacher_logits_dir = (
            Path(hand_teacher_logits_dir).resolve()
            if hand_teacher_logits_dir
            else None
        )
        if self.load_hand_teacher_logits and self.hand_teacher_logits_dir is None:
            raise ValueError(
                "hand_teacher_logits_dir is required when hand teacher logits are enabled"
            )
        if skeleton_dir:
            skeleton_dir = Path(skeleton_dir)
            if not skeleton_dir.is_absolute():
                skeleton_dir = PROJECT_ROOT / skeleton_dir
            self.skeleton_dir = skeleton_dir.resolve()
        else:
            self.skeleton_dir = None
        if hand42_skeleton_dir:
            hand42_skeleton_dir = Path(hand42_skeleton_dir)
            if not hand42_skeleton_dir.is_absolute():
                hand42_skeleton_dir = PROJECT_ROOT / hand42_skeleton_dir
            self.hand42_skeleton_dir = hand42_skeleton_dir.resolve()
        else:
            self.hand42_skeleton_dir = None
        self.expected_num_points = (
            int(expected_num_points) if expected_num_points is not None else None
        )
        if self.expected_num_points is not None and self.expected_num_points <= 0:
            raise ValueError("expected_num_points must be positive")
        
        # 高效缓存与后台预加载配置 (懒加载以确保 pickle 安全，适配 Windows 上的 PyTorch DataLoader 多进程环境)
        self.cache = {}
        self.cache_limit = int(cache_limit)
        if self.cache_limit < 0:
            raise ValueError("cache_limit must be non-negative")
        self.cache_keys = collections.deque()
        self.cache_lock = None
        self.executor = None
        self.num_prefetch_threads = num_prefetch_threads

    def _init_threading(self):
        """懒加载初始化线程锁和预读取线程池，防范多进程 pickling 崩溃"""
        if self.cache_lock is None:
            self.cache_lock = threading.Lock()
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=self.num_prefetch_threads)

    def __getstate__(self):
        """定义 pickling 时序列化的状态，排除不可序列化的锁和线程池对象"""
        state = self.__dict__.copy()
        state['cache_lock'] = None
        state['executor'] = None
        return state

    def __setstate__(self, state):
        """定义反序列化时的状态还原"""
        self.__dict__.update(state)
        self.cache_lock = None
        self.executor = None

        
    def __len__(self):
        return len(self.sample_ids)
        
    def _load_npy(self, path):
        """加载 numpy 特征文件，开启 mmap_mode='r' 以降低内存拷贝并加速 I/O"""
        abs_path = PROJECT_ROOT / path if not os.path.isabs(path) else Path(path)
        if not abs_path.exists():
            raise FileNotFoundError(f"未找到特征数据文件: {abs_path}")
        # 对于多流数据和 logits，使用 mmap_mode='r' 零拷贝内存映射方式加载
        return np.load(abs_path, mmap_mode='r', allow_pickle=True).astype(np.float32)
        
    def _load_sample(self, idx):
        """实际执行单个样本的磁盘载入与转换"""
        vid_id = self.sample_ids[idx]
        meta = self.global_index[vid_id]
        
        # 1. 加载骨架多流数据（形状为 [T, 42, 9]）
        skeleton_path = (
            self.skeleton_dir / f"{vid_id}.npy"
            if self.skeleton_dir is not None
            else meta['skeleton']
        )
        skeleton_data = self._load_npy(skeleton_path) # [T, 42, 9]
        if skeleton_data.ndim != 3:
            raise ValueError(
                f"Invalid skeleton rank for {vid_id}: expected [T,V,9], "
                f"got {skeleton_data.shape}"
            )
        if skeleton_data.shape[2] != 9:
            raise ValueError(
                f"Invalid skeleton channels for {vid_id}: expected 9, "
                f"got {skeleton_data.shape[2]}"
            )
        if (
            self.expected_num_points is not None
            and skeleton_data.shape[1] != self.expected_num_points
        ):
            raise ValueError(
                f"Invalid skeleton points for {vid_id}: expected "
                f"{self.expected_num_points}, got {skeleton_data.shape[1]}"
            )
        if self.hand42_skeleton_dir is not None:
            if skeleton_data.shape[1] != 77:
                raise ValueError(
                    "hand42 overlay requires a 77-point destination skeleton"
                )
            hand42_path = self.hand42_skeleton_dir / f"{vid_id}.npy"
            hand42_data = self._load_npy(hand42_path)
            expected_hand_shape = (skeleton_data.shape[0], 42, 9)
            if hand42_data.shape != expected_hand_shape:
                raise ValueError(
                    f"Invalid hand42 overlay shape for {vid_id}: expected "
                    f"{expected_hand_shape}, got {hand42_data.shape}"
                )
            skeleton_data = np.array(skeleton_data, copy=True)
            skeleton_data[:, 9:51, :] = hand42_data
        
        # 分离多流数据并转置为 [C, T, V] = [3, T, 42]
        # 注意：使用 np.array 进行内存复制，确保 mmap 数据从底层完全拷贝至内存，不再依赖文件句柄
        joints = np.array(skeleton_data[:, :, 0:3].transpose(2, 0, 1)) # [3, T, 42]
        bones = np.array(skeleton_data[:, :, 3:6].transpose(2, 0, 1))  # [3, T, 42]
        motion = np.array(skeleton_data[:, :, 6:9].transpose(2, 0, 1)) # [3, T, 42]
        
        # 如果只要 2D 坐标（例如只提取 x 和 y，剔除 z），做截断
        if self.in_channels == 2:
            joints = joints[:2]
            bones = bones[:2]
            motion = motion[:2]
            
        # 2. 加载强教师特征与 logits 监督信号
        teacher_feat = np.zeros((0, self.teacher_feature_dim), dtype=np.float32)
        teacher_logits = np.zeros(
            (0, self.teacher_num_classes), dtype=np.float32
        )
        hand_teacher_logits = np.zeros(
            (0, self.teacher_num_classes), dtype=np.float32
        )
        if self.load_teacher_features:
            teacher_feat_path = (
                self.teacher_features_dir / f"{vid_id}.npy"
                if self.teacher_features_dir is not None
                else meta['teacher_feat']
            )
            teacher_feat = np.array(self._load_npy(teacher_feat_path))
            if teacher_feat.ndim != 2 or teacher_feat.shape[1] != self.teacher_feature_dim:
                raise ValueError(
                    f"Invalid teacher feature shape for {vid_id}: "
                    f"{teacher_feat.shape}"
                )
        if self.load_teacher_logits:
            teacher_logits_path = (
                self.teacher_logits_dir / f"{vid_id}.npy"
                if self.teacher_logits_dir is not None
                else meta['teacher_logits']
            )
            teacher_logits = np.array(self._load_npy(teacher_logits_path))
            if (
                teacher_logits.ndim != 2
                or teacher_logits.shape[1] != self.teacher_num_classes
            ):
                raise ValueError(
                    f"Invalid teacher logit shape for {vid_id}: "
                    f"{teacher_logits.shape}"
                )
        if self.load_hand_teacher_logits:
            hand_teacher_logits_path = (
                self.hand_teacher_logits_dir / f"{vid_id}.npy"
            )
            hand_teacher_logits = np.array(
                self._load_npy(hand_teacher_logits_path)
            )
            if (
                hand_teacher_logits.ndim != 2
                or hand_teacher_logits.shape[1] != self.teacher_num_classes
            ):
                raise ValueError(
                    f"Invalid hand teacher logit shape for {vid_id}: "
                    f"{hand_teacher_logits.shape}"
                )
        if self.load_teacher_logits and self.load_hand_teacher_logits:
            if teacher_logits.shape[0] != hand_teacher_logits.shape[0]:
                raise ValueError(
                    f"Fused/hand teacher lengths differ for {vid_id}: "
                    f"{teacher_logits.shape[0]} != {hand_teacher_logits.shape[0]}"
                )
        if self.load_teacher_features and self.load_teacher_logits:
            if teacher_feat.shape[0] != teacher_logits.shape[0]:
                raise ValueError(
                    f"Teacher feature/logit lengths differ for {vid_id}: "
                    f"{teacher_feat.shape[0]} != {teacher_logits.shape[0]}"
                )
        teacher_length = max(teacher_feat.shape[0], teacher_logits.shape[0])
        hand_teacher_length = hand_teacher_logits.shape[0]
        
        # 3. 获取词与字符 IDs 标注
        gloss_ids = meta['gloss_ids']
        sentence_ids_word = meta['sentence_ids_word']
        sentence_ids_char = meta['sentence_ids_char']
        
        return {
            "vid": vid_id,
            "joints": torch.from_numpy(joints),
            "input_length": joints.shape[1],
            "bones": torch.from_numpy(bones),
            "motion": torch.from_numpy(motion),
            "teacher_feat": torch.from_numpy(teacher_feat),
            "teacher_logits": torch.from_numpy(teacher_logits),
            "hand_teacher_logits": torch.from_numpy(hand_teacher_logits),
            "teacher_num_classes": self.teacher_num_classes,
            "teacher_length": teacher_length,
            "hand_teacher_length": hand_teacher_length,
            "gloss_ids": torch.tensor(gloss_ids, dtype=torch.long),
            "sentence_ids_word": torch.tensor(sentence_ids_word, dtype=torch.long),
            "sentence_ids_char": torch.tensor(sentence_ids_char, dtype=torch.long),
        }
        
    def _preload_and_cache(self, idx):
        """后台线程异步预加载并加入 LRU 缓存"""
        self._init_threading()
        vid_id = self.sample_ids[idx]
        with self.cache_lock:
            if vid_id in self.cache:
                return
                
        try:
            sample_data = self._load_sample(idx)
            with self.cache_lock:
                if vid_id not in self.cache:
                    self.cache[vid_id] = sample_data
                    self.cache_keys.append(vid_id)
                    
                    # 缓存超限，按照 LRU 机制进行释放
                    while len(self.cache) > self.cache_limit:
                        old_key = self.cache_keys.popleft()
                        self.cache.pop(old_key, None)
        except Exception:
            # 捕获预加载异常，防止其打断主训练进程
            pass

    def __getitem__(self, idx):
        if self.cache_limit == 0:
            return self._apply_transform(self._load_sample(idx))
        self._init_threading()
        vid_id = self.sample_ids[idx]
        
        # 1. 启动未来样本（例如后 8 个样本）的异步预加载
        for offset in range(1, 9):
            next_idx = (idx + offset) % len(self.sample_ids)
            next_vid = self.sample_ids[next_idx]

            
            # 快速无锁检查
            if next_vid not in self.cache and self.executor._work_queue.qsize() < 32:
                self.executor.submit(self._preload_and_cache, next_idx)
                
        # 2. 读取当前样本（优先从缓存读取）
        with self.cache_lock:
            if vid_id in self.cache:
                return self._apply_transform(self.cache[vid_id])
                
        # 3. 若缓存未命中，执行同步磁盘载入并顺便写入缓存
        sample_data = self._load_sample(idx)
        with self.cache_lock:
            if vid_id not in self.cache:
                self.cache[vid_id] = sample_data
                self.cache_keys.append(vid_id)
                while len(self.cache) > self.cache_limit:
                    old_key = self.cache_keys.popleft()
                    self.cache.pop(old_key, None)
        return self._apply_transform(sample_data)

    def _apply_transform(self, sample):
        if self.transform is not None:
            sample = self.transform({
                key: value.clone() if torch.is_tensor(value) else value
                for key, value in sample.items()
            })
        if self.sequence_candidates is not None:
            sample = dict(sample)
            sample['sequence_candidates'] = copy.deepcopy(self.sequence_candidates[sample['vid']])
        return sample


def cslt_collate_fn(batch):
    """
    变长手语序列的 Batch padding 整理函数。
    将骨骼、教师特征、中文及 Gloss 用 0 (或 <PAD>) padding 至 Batch 内最大长度。
    """
    input_lengths = []
    teacher_lengths = []
    teacher_feature_lengths = []
    teacher_logit_lengths = []
    hand_teacher_lengths = []
    gloss_lengths = []
    word_lengths = []
    char_lengths = []
    
    for item in batch:
        input_lengths.append(item['joints'].shape[1]) # T
        teacher_feature_lengths.append(item['teacher_feat'].shape[0])
        teacher_logit_lengths.append(item['teacher_logits'].shape[0])
        hand_teacher_lengths.append(
            item.get(
                'hand_teacher_length',
                item.get(
                    'hand_teacher_logits',
                    item['teacher_logits'].new_zeros(
                        (0, item['teacher_logits'].shape[-1])
                    ),
                ).shape[0],
            )
        )
        teacher_lengths.append(
            item.get(
                'teacher_length',
                max(
                    item['teacher_feat'].shape[0],
                    item['teacher_logits'].shape[0],
                ),
            )
        )
        gloss_lengths.append(len(item['gloss_ids']))
        word_lengths.append(len(item['sentence_ids_word']))
        char_lengths.append(len(item['sentence_ids_char']))
        
    max_T = max(input_lengths)
    max_T_teacher_features = max(teacher_feature_lengths)
    max_T_teacher_logits = max(teacher_logit_lengths)
    max_T_hand_teacher = max(hand_teacher_lengths)
    max_G = max(gloss_lengths)
    max_W = max(word_lengths)
    max_C = max(char_lengths)
    
    batch_size = len(batch)
    teacher_num_classes = int(
        batch[0].get(
            "teacher_num_classes",
            batch[0]["teacher_logits"].shape[-1],
        )
    )
    if any(
        int(item.get("teacher_num_classes", item["teacher_logits"].shape[-1]))
        != teacher_num_classes
        for item in batch
    ):
        raise ValueError("All samples in a batch must share teacher_num_classes")
    V = batch[0]['joints'].shape[2] # 42 关节数
    C = batch[0]['joints'].shape[0] # 通道数
    
    # 1. 零填充骨架流与教师监督信号
    padded_joints = torch.zeros(batch_size, C, max_T, V)
    padded_bones = torch.zeros(batch_size, C, max_T, V)
    padded_motion = torch.zeros(batch_size, C, max_T, V)
    
    padded_teacher_feats = torch.zeros(
        batch_size,
        max_T_teacher_features,
        int(batch[0]["teacher_feat"].shape[-1]),
    )
    padded_teacher_logits = torch.zeros(
        batch_size,
        max_T_teacher_logits,
        teacher_num_classes,
    )
    padded_hand_teacher_logits = torch.zeros(
        batch_size,
        max_T_hand_teacher,
        teacher_num_classes,
    )
    
    # 2. 用 ID 0 (<PAD>) 填充文本和 Gloss 标记序列
    padded_gloss_ids = torch.zeros(batch_size, max_G, dtype=torch.long)
    padded_word_ids = torch.zeros(batch_size, max_W, dtype=torch.long)
    padded_char_ids = torch.zeros(batch_size, max_C, dtype=torch.long)
    
    vids = []
    for i, item in enumerate(batch):
        vids.append(item['vid'])
        
        # 填充多流骨架点
        t = input_lengths[i]
        padded_joints[i, :, :t, :] = item['joints']
        padded_bones[i, :, :t, :] = item['bones']
        padded_motion[i, :, :t, :] = item['motion']
        
        # 填充教师层
        t_teacher_features = teacher_feature_lengths[i]
        t_teacher_logits = teacher_logit_lengths[i]
        padded_teacher_feats[i, :t_teacher_features, :] = item['teacher_feat']
        padded_teacher_logits[i, :t_teacher_logits, :] = item['teacher_logits']
        hand_teacher_logits = item.get('hand_teacher_logits')
        if hand_teacher_logits is not None:
            t_hand_teacher = hand_teacher_lengths[i]
            padded_hand_teacher_logits[i, :t_hand_teacher, :] = hand_teacher_logits
        
        # 填充文本映射
        padded_gloss_ids[i, :gloss_lengths[i]] = item['gloss_ids']
        padded_word_ids[i, :word_lengths[i]] = item['sentence_ids_word']
        padded_char_ids[i, :char_lengths[i]] = item['sentence_ids_char']
        
    return {
        "vids": vids,
        **({"sequence_candidates": [item['sequence_candidates'] for item in batch]}
           if any('sequence_candidates' in item for item in batch) else {}),
        "joints": padded_joints.unsqueeze(-1), # [B, C, T, V, 1] 兼容标准 ST-GCN 多流输入
        "bones": padded_bones.unsqueeze(-1),   # [B, C, T, V, 1]
        "motion": padded_motion.unsqueeze(-1), # [B, C, T, V, 1]
        "input_lengths": torch.tensor(input_lengths, dtype=torch.long),
        "teacher_feats": padded_teacher_feats,
        "teacher_feature_lengths": torch.tensor(teacher_feature_lengths, dtype=torch.long),
        "temporal_unscaled": torch.tensor([bool(item.get("temporal_unscaled", True)) for item in batch], dtype=torch.bool),
        "kd_valid": torch.tensor([bool(item.get("kd_valid", True)) for item in batch], dtype=torch.bool),
        "teacher_logits": padded_teacher_logits,
        "teacher_lengths": torch.tensor(teacher_lengths, dtype=torch.long),
        "hand_teacher_logits": padded_hand_teacher_logits,
        "hand_teacher_lengths": torch.tensor(
            hand_teacher_lengths,
            dtype=torch.long,
        ),
        "gloss_ids": padded_gloss_ids,
        "gloss_lengths": torch.tensor(gloss_lengths, dtype=torch.long),
        "sentence_ids_word": padded_word_ids,
        "sentence_ids_char": padded_char_ids,
        "word_lengths": torch.tensor(word_lengths, dtype=torch.long),
        "char_lengths": torch.tensor(char_lengths, dtype=torch.long),
    }

if __name__ == '__main__':
    import sys
    
    # Windows 编码修复，防止在 GBK 控制台打印 UTF-8 或是 Unicode 报错，并开启行缓冲确保实时输出
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', line_buffering=True)

    print("=" * 60)
    print("开始对 CSLTDataset 和 cslt_collate_fn 进行读取测试...")
    print("=" * 60)
    
    from torch.utils.data import DataLoader
    
    try:
        # 1. 实例化 Dataset
        dataset = CSLTDataset(
            global_index_path="data/csl_daily/vocabularies/global_index.json",
            subset="train",
            in_channels=3
        )
        print(f"成功加载 CSLTDataset，总计 {len(dataset)} 个训练样本。")
        
        # 2. 实例化 DataLoader
        dataloader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            collate_fn=cslt_collate_fn
        )
        
        # 3. 提取第一个批次
        batch = next(iter(dataloader))
        
        print("\n第一个 Batch 数据维度校验:")
        print(f"  - 样本 VIDs: {batch['vids']}")
        print(f"  - joints 形状 (B, C, T, V, 1): {batch['joints'].shape}")
        print(f"  - bones 形状  (B, C, T, V, 1): {batch['bones'].shape}")
        print(f"  - motion 形状 (B, C, T, V, 1): {batch['motion'].shape}")
        print(f"  - input_lengths  (B): {batch['input_lengths'].tolist()}")
        print(f"  - teacher_feats  (B, T_t, 1024): {batch['teacher_feats'].shape}")
        print(f"  - teacher_logits (B, T_t, 2001): {batch['teacher_logits'].shape}")
        print(f"  - teacher_lengths(B): {batch['teacher_lengths'].tolist()}")
        print(f"  - gloss_ids      (B, G): {batch['gloss_ids'].shape}")
        print(f"  - gloss_lengths  (B): {batch['gloss_lengths'].tolist()}")
        print(f"  - word_lengths   (B): {batch['word_lengths'].tolist()}")
        print(f"  - char_lengths   (B): {batch['char_lengths'].tolist()}")
        
        print("\n所有通道与时序 Padding 校验成功！数据管线完全就绪。")
        print("=" * 60)
        
    except Exception as e:
        print(f"测试遇到异常: {str(e)}")
        import traceback
        traceback.print_exc()
