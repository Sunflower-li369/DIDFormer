import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets.dataset_word import Word_dataset
from networks.DIDFormer import DIDFormer
from trainer_word import trainer_word

def set_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, default="/data1/DIDFormer/data/WORD")
    parser.add_argument("--preprocessed_root_path", type=str, default="/data1/DIDFormer/data/WORD_preprocessed")
    parser.add_argument("--val_root_path", type=str, default="/data1/DIDFormer/data/WORD_preprocessed")
    parser.add_argument("--test_root_path", type=str, default="/data1/DIDFormer/data/WORD/WORD_preprocessed_test")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_classes",type=int, default=17)
    parser.add_argument("--batch_size", type=int, default=18)
    parser.add_argument("--max_epochs", type=int, default=250)
    parser.add_argument("--base_lr",type=float,default=0.03)
    parser.add_argument("--num_workers",type=int, default=8)
    parser.add_argument("--eval_interval",type=int,default=10)
    parser.add_argument("--n_gpu",type=int,default=3)
    parser.add_argument("--output_dir", type=str, default="./model_out_word_DIDFormer")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--model_name",
        type=str,
        default="DIDFormer"
    )

    args=parser.parse_args()

    set_seed(args.seed)

    net=DIDFormer(num_classes=args.num_classes)
    net=net.cuda(0)

    print("Model: DIDFormer")

    if os.path.exists(args.preprocessed_root_path):
        db_train=Word_dataset(
            base_dir=args.root_path,
            split="train",
            img_size=args.img_size,
            preprocessed_dir=args.preprocessed_root_path
        )


    else:
        db_train=Word_dataset(
            base_dir=args.root_path,
            split="train",
            img_size=args.img_size)

    train_loader=DataLoader(
        db_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    print(f"Training samples: {len(db_train)}")

    trainer_word(
        args=args,
        net=net,
        train_loader=train_loader,
        output_dir=args.output_dir
    )