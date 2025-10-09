import copy
import logging
import time

import numpy as np
import pdb
import torch
from torch import nn
from experiments.model_trainer import ModelTrainer


class MyModelTrainer(ModelTrainer):
    def __init__(self, model, args=None, logger=None):
        super().__init__(model, args)
        self.args = args
        self.logger = logger
        self.body_params = [p for name, p in model.named_parameters() if 'linear' not in name]
        self.head_params = [p for name, p in model.named_parameters() if 'linear' in name]

    def get_model_params(self):
        return copy.deepcopy(self.model.cpu().state_dict())

    def set_model_params(self, model_parameters):
        self.model.load_state_dict(model_parameters, strict=False)

    def get_trainable_params(self):
        dict = {}
        for name, param in self.model.named_parameters():
            dict[name] = param
        return dict

    def train(self, train_data, test_data, device, args, round):

        # test
        test_local_metrics = self.test(test_data, device, args)
        p_test_acc = np.array(test_local_metrics['test_correct']) / np.array(test_local_metrics['test_total'])
        self.logger.info('acc_before: {:.5f}'.format(p_test_acc))

        # train
        model = self.model
        model.to(device)
        model.train()

        # model_params = [p for name, p in model.named_parameters() if 'linear' in name]
        model_params = [p for name, p in model.named_parameters()]
        for param in model_params:
            param.requires_grad = True

        criterion = nn.CrossEntropyLoss().to(device)


        optimizer = torch.optim.SGD(model_params, lr=args.lr * (args.lr_decay ** round),
                                         momentum=args.momentum, weight_decay=args.wd)
        for epoch in range(args.local_epochs):
            epoch_loss = []
            for batch_idx, (x, labels) in enumerate(train_data):
                x, labels = x.to(device), labels.to(device)
                model.zero_grad()
                log_probs, _ = model(x)
                loss = criterion(log_probs, labels.long())
                loss.backward()
                # to avoid nan loss
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10)
                optimizer.step()
                epoch_loss.append(loss.item())

            self.logger.info('Client Index = {}\tEpoch: {}\tLoss: {:.6f}'.format(
                self.id, epoch, sum(epoch_loss) / len(epoch_loss)))

        return test_local_metrics

    def test(self, test_data, device, args):
        model = self.model

        model.to(device)
        model.eval()

        metrics = {
            'test_correct': 0,
            'test_loss': 0,
            'test_total': 0
        }

        criterion = nn.CrossEntropyLoss().to(device)

        with torch.no_grad():
            for batch_idx, (x, target) in enumerate(test_data):
                x = x.to(device)
                target = target.to(device)
                pred,_ = model(x)
                loss = criterion(pred, target.long())

                _, predicted = torch.max(pred, -1)
                correct = predicted.eq(target).sum()

                metrics['test_correct'] += correct.item()
                metrics['test_loss'] += loss.item() * target.size(0)
                metrics['test_total'] += target.size(0)
        return metrics

    def test_on_the_server(self, train_data_local_dict, test_data_local_dict, device, args=None) -> bool:
        return False

    def train_kd(self, public_data, w_nei, device, args, round):
        model = self.model
        model.to(device)
        model.train()

        encoder_params = [p for name, p in model.named_parameters() if 'linear' not in name]
        decoder_params = [p for name, p in model.named_parameters() if 'linear' in name]

        for param in encoder_params:
            param.requires_grad = True
        for param in decoder_params:
            param.requires_grad = False

        mse_kd = nn.MSELoss().to(device)

        encoder_optimizer = torch.optim.SGD(encoder_params, lr=args.lr * (args.lr_decay ** round),
                                         momentum=args.momentum, weight_decay=args.wd)

        for epoch in range(args.kd_epochs):
            epoch_loss = []
            for batch_idx, (x, _) in enumerate(public_data):
                x = x.to(device)
                with torch.no_grad():
                    nei_feature_list = self.computer_nei_feature(model, w_nei, x, args.kd_layers)
                    agg_teacher_feat  = self.aggregate_feature_mean(nei_feature_list)
                    agg_teacher_feat = agg_teacher_feat.detach()

                encoder_optimizer.zero_grad()
                _, representations = model(x)
                loss = mse_kd(representations[args.kd_layers], agg_teacher_feat)
                loss.backward()
                # to avoid nan loss
                # torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10)
                encoder_optimizer.step()
                epoch_loss.append(loss.item())
            self.logger.info('Feature KD Client Index = {}\tEpoch: {}\tLoss: {:.6f}'.format(
                self.id, epoch, sum(epoch_loss) / len(epoch_loss)))

    def computer_nei_feature(self, model, w_nei, x, kd_level = 3):
        nei_feature_list = []
        nei_model = copy.deepcopy(model)
        for param in w_nei:
            nei_model.load_state_dict(param)
            nei_model.eval()
            with torch.no_grad():
                _, representaions = nei_model(x)
                nei_feature_list.append(representaions[kd_level])
        return nei_feature_list

    def aggregate_feature_mean(self, feats, weights=None):

        T = len(feats)

        # 归一化权重
        if weights is None:
            w = torch.full((T,), 1.0 / T, device=feats[0].device, dtype=feats[0].dtype)
        else:
            w = torch.as_tensor(weights, device=feats[0].device, dtype=feats[0].dtype)
            w = w / (w.sum() + 1e-12)

        # [T, B, C, H, W]
        stack = torch.stack([f.detach() for f in feats], dim=0)
        # 按 teacher 维做加权和
        out = (stack * w.view(T, 1, 1, 1, 1)).sum(dim=0)
        return out