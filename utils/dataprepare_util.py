from api.data_preprocessing.cifar100.data_loader import load_partition_data_cifar100
from api.data_preprocessing.cifar10.data_loader import load_partition_data_cifar10
import os

def load_data(args, dataset_name, logger):
    logger.info("Preparing the dataset {} with non-iid {} and alpha {}".format(dataset_name,args.partition_method,args.partition_alpha))

    if dataset_name == "cifar10":
        args.data_dir = os.path.join(args.data_dir, "cifar10")
        train_data_num, test_data_num, train_data_global, test_data_global, \
        train_data_local_num_dict, train_data_local_dict, test_data_local_dict, \
        class_num = load_partition_data_cifar10(args.data_dir, args.partition_method,
                                args.partition_alpha, args.num_clients, args.batch_size, logger)
    elif dataset_name == "cifar100":
        args.data_dir = os.path.join(args.data_dir, "cifar100")
        train_data_num, test_data_num, train_data_global, test_data_global, \
        train_data_local_num_dict, train_data_local_dict, test_data_local_dict, \
        class_num = load_partition_data_cifar100(args.data_dir, args.partition_method,
                                                args.partition_alpha, args.num_clients, args.batch_size, logger)


    dataset = [train_data_num, test_data_num, train_data_global, test_data_global,
               train_data_local_num_dict, train_data_local_dict, test_data_local_dict, class_num]

    logger.info("Finished data preparation in {} clients".format(args.num_clients))
    return dataset