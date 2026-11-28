# 安卓连续中文句子输出

2026-10-31 更新：新包默认使用训练的本机小模型，详见 [本机中文句子生成](android-offline-chinese-sentences.md)。下文保留 10 月 30 日在线版本的开发记录。

2026-10-30 开发版本：摄像头与 CTC 识别仍在本机执行，每句结束后把 gloss 交给在线语言模型还原为自然中文，译文逐句追加。

## 使用

1. 安装 `deliverables/android-sentences-20261030/` 中的 Debug APK。`holistic` 包使用集成 Holistic 前端；`three-tasks` 包保留原三个 Tasks 前端。两个包的应用 ID 相同，同一手机一次安装一个。
2. 在翻译面板点设置图标，或从个人页进入设置 → 中文句子生成。
3. 填写完整 HTTPS 接口地址、模型名称和 API 密钥并保存。默认配置为北京地域的通义千问：

   - 接口：`https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`
   - 模型：`qwen-plus`
   - 密钥：填写用户自己的北京地域百炼密钥。

   也支持其他使用相同 Chat Completions 请求/响应格式的服务。密钥必须与所填接口的地域和权限一致。[服务商接口说明](https://www.alibabacloud.com/help/en/model-studio/model-calling-in-sub-workspace)。
4. 双手保持在画面内，表达完整一句手语；停顿、放下双手，或点击“完成这句”。应用先运行本地识别，再显示“正在生成中文”。
5. 下一句会追加在前一句下面。译文可以滚动、选中和复制，直到手动清空。生成成功后朗读新句子。
6. 网络、鉴权或服务错误会保留本句并显示原因。修改配置或恢复网络后，点“重试失败句子”，原有译文与失败句子的位置保持不变。相同内容的两句不会被合并。

密钥留空并保存可停用后续在线生成。已提交的远端请求可能已经在服务商处处理；“清空对话”会取消本机请求并忽略旧结果。

## 处理流程

```text
CameraX → MediaPipe 77 点 → 一句完整片段 → 本地 CTC gloss
       → HTTPS 在线句子生成 → 自然中文 → 连续译文与中文朗读
```

- 主翻译页仅显示生成后的中文，不把 gloss 拼接文本当作译文。
- 句子模式在片段结束后运行完整 CTC，不再连续推理半句前缀。恰好结束在旧前缀推理帧数上的片段也会提交。
- 原有稳定端点规则继续使用；短时丢手增加 800 ms 宽限。手动完成后等待新的手部运动，防止静止姿势立刻重复生成。
- 本地模型与最终推理 FIFO 队列由 ViewModel 持有；新一句不再覆盖前一句，旋转屏幕或切换应用语言重建 Activity 时，已提交的识别工作继续执行。清空用代次标记隔离仍在执行的旧原生推理。
- 在线生成逐句串行，每次只发送当前 gloss 和最多两句已经完成的前文。提示词要求保持人称、否定、疑问、时间、数量和专有名词，不增加事实。
- 同时最多自动处理 16 条在线待处理任务。超出部分保留为可重试条目，不静默丢弃。清空会同时清理本地待推理和在线待生成工作，并隔离已开始的旧推理结果。
- 网络调用支持取消、超时、鉴权/限流/服务错误提示；不自动重试付费调用，不跟随重定向，不记录请求文本或密钥。空响应、截断响应、仍以中文词间空格呈现的响应不会被当作成功译文。
- API 设置使用独立的加密 SharedPreferences，不进入账号同步、云备份或设备迁移。摄像头画面与视频不上传。对话条目保存在 ViewModel 内存中，可跨 Activity 配置重建保留；不保存为永久聊天历史。

## 开发检查与范围

已通过 36 项 JVM 软件检查：配置校验、请求/响应协议、模拟传输错误与取消、句子顺序与上下文、失败重试、清空与重复句子、最终推理排队与保留、完整片段和界面状态。

`assembleThreeTasksDebug` 与 `assembleHolisticCanaryDebug` 均构建成功。安装包和 SHA-256 见交付目录的 `build-info.json`。

依用户要求，本轮未运行 CSL-Daily 数据集评测、手机性能或稳定性评测，也未使用真实密钥调用付费服务。实际联网生成、中文朗读和手机界面尚未经真机验证；现有端点切分和识别精度的发布阻塞项继续保留。语言模型只负责把识别结果还原成句子，无法保证纠正前端漏识别或误识别。

复现本轮软件检查：在 `android/` 下用 Gradle 8.13 执行：

```powershell
gradle :app:testThreeTasksDebugUnitTest `
  --tests com.example.srt_app.ml.FinalRecognitionQueueTest `
  --tests com.example.srt_app.ml.SentenceTranslationTest `
  --tests com.example.srt_app.ml.OnlineSentenceGeneratorTest `
  --tests com.example.srt_app.ml.InferenceRequestSchedulerTest `
  --tests com.example.srt_app.ml.HolisticSequenceBufferTest `
  --tests com.example.srt_app.ui.TranslatorUiModelTest `
  :app:assembleThreeTasksDebug :app:assembleHolisticCanaryDebug --console=plain
```
