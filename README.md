# [DIDFormer: Unlocking differential attention inspired dual feature representations for multi-organ segmentation]


![Our DIDFormer](./framework.jpg)

## Updates

- 2026.12.6


### Datasets
Download the Synapse dataset from [here](https://drive.google.com/uc?export=download&id=18I9JHH_i0uuEDg-N6d7bfMdf7Ut6bhBi).


### Training and Testing

1) Install the Requirements:

    `pip install -r requirements.txt`

2) Train:
    ```bash
    python train.py --batch_size 24 --max_epochs 600 --module networks.DIDFormer.DIDFormer --eval_interval 20 
    ```

 3) Test:
    ```bash
    python test.py --batch_size 24 --max_epochs 600 --module networks.DIDFormer.DIDFormer --eval_interval 20 
    ```

## Experiment Results
![Synapse](./synapse.png)
