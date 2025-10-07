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

        criterion = nn.CrossEntropyLoss().to(device)


        optimizer = torch.optim.SGD(model_params, lr=args.lr * (args.lr_decay ** round),
                                         momentum=args.momentum, weight_decay=args.wd)
        for epoch in range(args.local_epochs):
            epoch_loss = []
            for batch_idx, (x, labels) in enumerate(train_data):
                x, labels = x.to(device), labels.to(device)
                model.zero_grad()
                log_probs = model(x)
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
                pred = model(x)
                loss = criterion(pred, target.long())

                _, predicted = torch.max(pred, -1)
                correct = predicted.eq(target).sum()

                metrics['test_correct'] += correct.item()
                metrics['test_loss'] += loss.item() * target.size(0)
                metrics['test_total'] += target.size(0)
        return metrics

    def test_on_the_server(self, train_data_local_dict, test_data_local_dict, device, args=None) -> bool:
        return False


