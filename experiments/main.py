#!/usr/bin/env python
import argparse
# from api.servers.serveravg import FedAvg
# from api.servers.serverFedProx import FedProx
# from api.servers.serverpFedGen import FedGen
# from api.servers.serverFkd import FedFkd
import os
import logging
import torch
from utils.dataprepare_util import load_data
from utils.model_util import create_model
from experiments.my_model_trainer import MyModelTrainer
from experiments.dispfd import  dispfd

# def create_server_n_user(args, i):
#     model = create_model(args.model, args.dataset, args.algorithm)
#     if ('FedAvg' in args.algorithm):
#         server=FedAvg(args, model, i)
#     # elif 'FedGen' in args.algorithm:
#     #     server=FedGen(args, model, i)
#     elif ('FedProx' in args.algorithm):
#         server = FedProx(args, model, i)
#     elif ('FedFKD' in args.algorithm):
#         server = FedFkd(args, model, i)
#     else:
#         print("Algorithm {} has not been implemented.".format(args.algorithm))
#         exit()
#     return server
#
#
# def run_job(args, i):
#     torch.manual_seed(i)
#     print("\n\n         [ Start training iteration {} ]           \n\n".format(i))
#     # Generate model
#     server = create_server_n_user(args, i)
#     if args.train:
#         server.train(args)
#         server.test()
def logger_config(log_path, logging_name):
    logger = logging.getLogger(logging_name)
    logger.setLevel(level=logging.DEBUG)
    handler = logging.FileHandler(log_path, mode='w',encoding='UTF-8')
    handler.setLevel(level=logging.DEBUG)
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

def main(args):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_name = args.algorithm + str(args.seed) + '.log'
    log_path = os.path.join(project_root, 'log', args.dataset, log_name)
    logger = logger_config(log_path=log_path, logging_name=log_name)

    args.data_dir = os.path.join(project_root, args.data_dir)

    logger.info("=" * 80)
    logger.info("Summary of training process:")
    logger.info("Algorithm: {}".format(args.algorithm))
    logger.info("Batch size: {}".format(args.batch_size))
    logger.info("Learing rate       : {}".format(args.lr))
    # logger.info("Ensemble learing rate       : {}".format(args.ensemble_lr))
    # logger.info("Average Moving       : {}".format(args.beta))
    logger.info("Subset of users      : {}".format(args.num_clients))
    logger.info("Number of global rounds       : {}".format(args.num_rounds))
    logger.info("Number of local rounds       : {}".format(args.local_epochs))
    logger.info("Dataset       : {}".format(args.dataset))
    logger.info("Local Model       : {}".format(args.model))
    logger.info("Device            : {}".format(args.device))
    logger.info("=" * 80)


    # for i in range(args.times):
    #     run_job(args, i)
    # print("Finished training.")

    # prepare data
    dataset = load_data(args, args.dataset, logger)

    # create model.
    model = create_model(model_name=args.model, class_num=len(dataset[-1][0]))
    model_trainer = MyModelTrainer(model, args, logger)
    logger.info(model)

    print("torch version{}".format(torch.__version__))
    device = torch.device("cuda:" + str(args.gpu) if torch.cuda.is_available() else "cpu")
    dispfd(dataset, device, args, model_trainer, logger).train()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--train", type=int, default=1, choices=[0,1])
    parser.add_argument("--algorithm", type=str, default="Fedfkd")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gen_batch_size", type=int, default=32, help='number of samples from generator')
    parser.add_argument('--client_optimizer', type=str, default='sgd',help='SGD with momentum')
    parser.add_argument('--lr', type=float, default=0.1, metavar='LR',help='learning rate')
    parser.add_argument('--lr_decay', type=float, default=0.99, metavar='LR_decay',help='learning rate decay')
    parser.add_argument('--wd', help='weight decay parameter', type=float, default=5e-4)
    parser.add_argument("--personal_learning_rate", type=float, default=0.01, help="Personalized learning rate to caculate theta aproximately using K steps")
    parser.add_argument("--ensemble_lr", type=float, default=1e-4, help="Ensemble learning rate.")
    parser.add_argument("--beta", type=float, default=1.0, help="Average moving parameter for pFedMe, or Second learning rate of Per-FedAvg")
    parser.add_argument("--lamda", type=int, default=1, help="Regularization term")
    parser.add_argument("--mix_lambda", type=float, default=0.1, help="Mix lambda for FedMXI baseline")
    parser.add_argument("--embedding", type=int, default=0, help="Use embedding layer in generator network")
    parser.add_argument("--num_rounds", type=int, default=300)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--kd_epochs", type=int, default=5)
    parser.add_argument("--kd_layers", type=int, default=3)
    parser.add_argument("--num_clients", type=int, default=100, help="Number of clients")
    parser.add_argument("--frac", type=float, default=0.1, help="communication fraction each round")
    parser.add_argument("--K", type=int, default=1, help="Computation steps")
    parser.add_argument("--times", type=int, default=1, help="running time")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu","cuda"], help="run device (cpu | cuda)")
    parser.add_argument("--result_path", type=str, default="results", help="directory path to save results")
    parser.add_argument('--partition_method', type=str, default='dir', metavar='N')
    parser.add_argument('--partition_alpha', type=float, default=0.3, metavar='PA',help='available parameters for data partition method')
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument('--data_dir', type=str, default='data', help='data directory, please feel free to change the directory to the right place')
    parser.add_argument("--cs", type=str, default='random')
    parser.add_argument('--gpu', type=int, default=0,help='gpu')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='N',help='momentum')

    args = parser.parse_args()
    main(args)
