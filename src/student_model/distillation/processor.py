#!/usr/bin/env python
# pylint: disable=W0201
import json
import os
import sys
import argparse
from pathlib import Path
import yaml
import numpy as np

STUDENT_MODEL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STUDENT_MODEL_ROOT not in sys.path:
    sys.path.insert(0, STUDENT_MODEL_ROOT)

# torch
import torch
import torch.nn as nn
import torch.optim as optim

# torchlight
import torchlight
from torchlight import str2bool
from torchlight import DictAction
from torchlight import import_class

try:
    from .io import IO
    from .reproducibility import (
        build_input_manifest,
        make_generator,
        seed_everything,
        seed_worker,
    )
except ImportError:
    from distillation.io import IO
    from distillation.reproducibility import (
        build_input_manifest,
        make_generator,
        seed_everything,
        seed_worker,
    )

class Processor(IO):
    """
        Base Processor
    """

    def __init__(self, argv=None):

        self.load_arg(argv)
        self.reproducibility_state = seed_everything(
            self.arg.seed,
            deterministic=self.arg.deterministic,
            warn_only=self.arg.deterministic_warn_only,
        )
        self.init_environment()
        self.write_reproducibility_manifest()
        self.load_model()
        self.load_weights()
        self.gpu()
        self.load_data()
        self.load_optimizer()

    def init_environment(self):

        super().init_environment()
        self.result = dict()
        self.iter_info = dict()
        self.epoch_info = dict()
        self.meta_info = dict(epoch=0, iter=0)
        self.best_top1 = float('-inf')

    def write_reproducibility_manifest(self):
        self.io.print_log(
            'Hashing declared inputs for reproducibility manifest '
            '(mode: {})...'.format(self.arg.input_hash_mode)
        )
        manifest = build_input_manifest(
            self.arg,
            project_root=Path.cwd(),
            reproducibility_state=self.reproducibility_state,
        )
        manifest['arguments'] = json.loads(
            json.dumps(vars(self.arg), default=str)
        )
        output_path = Path(self.arg.work_dir) / 'reproducibility_manifest.json'
        temporary_path = output_path.with_suffix('.json.tmp')
        temporary_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding='utf-8',
        )
        temporary_path.replace(output_path)
        self.io.print_log(
            'Reproducibility manifest: {}'.format(output_path)
        )
        if not self.reproducibility_state[
                'python_hash_seed_set_at_launch']:
            self.io.print_log(
                '[WARN] PYTHONHASHSEED was not set to {} before Python '
                'started. The launcher now sets it for future child '
                'processes, but exact hash randomization for this process '
                'cannot be changed after startup.'.format(self.arg.seed)
            )

    def load_optimizer(self):
        pass

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        if 'debug' not in self.arg.train_feeder_args:
            self.arg.train_feeder_args['debug'] = self.arg.debug
        self.data_loader = dict()
        if self.arg.phase == 'train':
            self.train_data_generator = make_generator(self.arg.seed)
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.train_feeder_args),
                batch_size=self.arg.batch_size,
                shuffle=True,
                num_workers=self.arg.num_worker * torchlight.ngpu(
                    self.arg.device),
                drop_last=True,
                worker_init_fn=seed_worker,
                generator=self.train_data_generator)
        if self.arg.test_feeder_args:
            self.test_data_generator = make_generator(self.arg.seed + 1)
            self.data_loader['test'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.test_feeder_args),
                batch_size=self.arg.test_batch_size,
                shuffle=False,
                num_workers=self.arg.num_worker * torchlight.ngpu(
                    self.arg.device),
                worker_init_fn=seed_worker,
                generator=self.test_data_generator)

    def _maybe_save_best_top1(self, top1):
        if top1 is None or float(top1) <= self.best_top1:
            return False
        self.best_top1 = float(top1)
        self.io.save_model(self.model, 'best_model_by_top1.pt')
        metrics = {
            'epoch': int(self.meta_info['epoch']) + 1,
            'top1': self.best_top1,
            'top1_percent': self.best_top1 * 100.0,
        }
        output_path = Path(self.arg.work_dir) / 'best_metrics.json'
        temporary_path = output_path.with_suffix('.json.tmp')
        temporary_path.write_text(
            json.dumps(metrics, indent=2, sort_keys=True),
            encoding='utf-8',
        )
        temporary_path.replace(output_path)
        self.io.print_log(
            'Updated Top-1 best model: {:.2f}% at {}'.format(
                metrics['top1_percent'],
                Path(self.arg.work_dir) / 'best_model_by_top1.pt',
            )
        )
        return True

    def show_epoch_info(self):
        for k, v in self.epoch_info.items():
            self.io.print_log('\t{}: {}'.format(k, v))
        if self.arg.pavi_log:
            self.io.log('train', self.meta_info['iter'], self.epoch_info)

    def show_iter_info(self):
        if self.meta_info['iter'] % self.arg.log_interval == 0:
            info ='\tIter {} Done.'.format(self.meta_info['iter'])
            for k, v in self.iter_info.items():
                if isinstance(v, float):
                    info = info + ' | {}: {:.4f}'.format(k, v)
                else:
                    info = info + ' | {}: {}'.format(k, v)

            self.io.print_log(info)

            if self.arg.pavi_log:
                self.io.log('train', self.meta_info['iter'], self.iter_info)

    def train(self):
        for _ in range(100):
            self.iter_info['loss'] = 0
            self.show_iter_info()
            self.meta_info['iter'] += 1
        self.epoch_info['mean loss'] = 0
        self.show_epoch_info()

    def test(self):
        for _ in range(100):
            self.iter_info['loss'] = 1
            self.show_iter_info()
        self.epoch_info['mean loss'] = 1
        self.show_epoch_info()

    def start(self):
        self.io.print_log('Parameters:\n{}\n'.format(str(vars(self.arg))))

        # training phase
        if self.arg.phase == 'train':
            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                self.meta_info['epoch'] = epoch

                # training
                self.io.print_log('Training epoch: {}'.format(epoch))
                self.train()
                self.io.print_log('Done.')

                # save model
                if ((epoch + 1) % self.arg.save_interval == 0) or (
                        epoch + 1 == self.arg.num_epoch):
                    filename = 'epoch{}_model.pt'.format(epoch + 1)
                    self.io.save_model(self.model, filename)

                # evaluation
                if ((epoch + 1) % self.arg.eval_interval == 0) or (
                        epoch + 1 == self.arg.num_epoch):
                    self.io.print_log('Eval epoch: {}'.format(epoch))
                    metrics = self.test()
                    top1 = None
                    if isinstance(metrics, dict):
                        top1 = metrics.get('top1')
                    if top1 is None:
                        top1 = self.epoch_info.get('top1')
                    self._maybe_save_best_top1(top1)
                    self.io.print_log('Done.')
        # test phase
        elif self.arg.phase == 'test':

            # the path of weights must be appointed
            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')
            self.io.print_log('Model:   {}.'.format(self.arg.model))
            self.io.print_log('Weights: {}.'.format(self.arg.weights))

            # evaluation
            self.io.print_log('Evaluation Start:')
            self.test()
            self.io.print_log('Done.\n')

            # save the output of model
            if self.arg.save_result:
                result_dict = dict(
                    zip(self.data_loader['test'].dataset.sample_name,
                        self.result))
                self.io.save_pkl(result_dict, 'test_result.pkl')

    @staticmethod
    def get_parser(add_help=False):

        #region arguments yapf: disable
        # parameter priority: command line > config > default
        parser = argparse.ArgumentParser( add_help=add_help, description='Base Processor')

        parser.add_argument('-w', '--work_dir', default='./work_dir/tmp', help='the work folder for storing results')
        parser.add_argument('-c', '--config', default=None, help='path to the configuration file')

        # processor
        parser.add_argument('--phase', default='train', help='must be train or test')
        parser.add_argument('--save_result', type=str2bool, default=False, help='if ture, the output of the model will be stored')
        parser.add_argument('--start_epoch', type=int, default=0, help='start training from which epoch')
        parser.add_argument('--num_epoch', type=int, default=80, help='stop training in which epoch')
        parser.add_argument('--use_gpu', type=str2bool, default=True, help='use GPUs or not')
        parser.add_argument('--device', type=int, default=0, nargs='+', help='the indexes of GPUs for training or testing')
        parser.add_argument('--seed', type=int, default=42, help='global random seed')
        parser.add_argument('--deterministic', type=str2bool, default=True, help='enable deterministic PyTorch and CUDA algorithms')
        parser.add_argument('--deterministic_warn_only', type=str2bool, default=False, help='warn instead of raising when an operation has no deterministic implementation')
        parser.add_argument('--input_hash_mode', choices=['none', 'metadata', 'full'], default='full', help='input provenance hashing level')

        # visulize and debug
        parser.add_argument('--log_interval', type=int, default=100, help='the interval for printing messages (#iteration)')
        parser.add_argument('--save_interval', type=int, default=10, help='the interval for storing models (#iteration)')
        parser.add_argument('--eval_interval', type=int, default=5, help='the interval for evaluating models (#iteration)')
        parser.add_argument('--save_log', type=str2bool, default=True, help='save logging or not')
        parser.add_argument('--print_log', type=str2bool, default=True, help='print logging or not')
        parser.add_argument('--pavi_log', type=str2bool, default=False, help='logging on pavi or not')

        # feeder
        parser.add_argument('--feeder', default='feeder.feeder', help='data loader will be used')
        parser.add_argument('--num_worker', type=int, default=4, help='the number of worker per gpu for data loader')
        parser.add_argument('--train_feeder_args', action=DictAction, default=dict(), help='the arguments of data loader for training')
        parser.add_argument('--test_feeder_args', action=DictAction, default=dict(), help='the arguments of data loader for test')
        parser.add_argument('--batch_size', type=int, default=256, help='training batch size')
        parser.add_argument('--test_batch_size', type=int, default=256, help='test batch size')
        parser.add_argument('--debug', action="store_true", help='less data, faster loading')

        # model
        parser.add_argument('--model', default=None, help='the model will be used')
        parser.add_argument('--model_args', action=DictAction, default=dict(), help='the arguments of model')
        parser.add_argument('--weights', default=None, help='the weights for network initialization')
        parser.add_argument('--ignore_weights', type=str, default=[], nargs='+', help='the name of weights which will be ignored in the initialization')
        #endregion yapf: enable

        return parser
