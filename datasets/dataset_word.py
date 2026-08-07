import os
import numpy as np
import nibabel as nib
from scipy import ndimage
from torch.utils.data import Dataset
import torch
import imgaug.augmenters as iaa
from imgaug.augmentables.segmaps import SegmentationMapsOnImage


def augment_seg(aug, image, label):
    """对图像和标签进行同步增强"""
    segmap = SegmentationMapsOnImage(label.squeeze().astype(np.int32), shape=image.shape)
    img_input = image.squeeze()
    image_aug, segmap_aug = aug(image=img_input, segmentation_maps=segmap)
    return image_aug[..., np.newaxis], segmap_aug.get_arr()[..., np.newaxis]


class Word_dataset(Dataset):
    def __init__(self, base_dir, list_dir=None, split="train", transform=None, img_size=224):
        self.transform = transform
        self.split = split
        self.base_dir = base_dir
        self.img_size = img_size
        self.sample_list = []
        self.use_preprocessed = False

        if not os.path.exists(base_dir):
            raise ValueError(f"Data directory does not exist: {base_dir}")

        all_files = os.listdir(base_dir)
        npy_files = [f for f in all_files if f.endswith('.npy')]

        if len(npy_files) > 0:
            self.use_preprocessed = True
            print(f"Found {len(npy_files)} .npy slices in {base_dir}. Using preprocessed data mode.")

            if split == "train":
                keyword = "train"
            elif split == "val":
                keyword = "val"
            elif split == "test":
                keyword = "test"
            else:
                raise ValueError(f"Unsupported split: {split}")

            self.sample_list = [
                os.path.join(base_dir, f)
                for f in npy_files
                if keyword in f
            ]

            if len(self.sample_list) == 0:
                print(f"Warning: No files containing '{keyword}' found. Loading all {len(npy_files)} files for {split}.")
                self.sample_list = [os.path.join(base_dir, f) for f in npy_files]

            self.sample_list = sorted(self.sample_list)

            if self.split == "train":
                self.img_aug = iaa.Sequential([
                    iaa.Affine(rotate=(-20, 20)),
                    iaa.Multiply((0.8, 1.2)),
                    iaa.GaussianBlur(sigma=(0.0, 1.0))
                ])
            else:
                self.img_aug = None

        else:
            print(f"No .npy files found in {base_dir}. Falling back to .nii.gz mode.")
            self.use_preprocessed = False

            if split == "train":
                image_dir = os.path.join(base_dir, 'imagesTr')
                label_dir = os.path.join(base_dir, 'labelsTr')
            elif split == "val":
                image_dir = os.path.join(base_dir, 'imagesVal')
                label_dir = os.path.join(base_dir, 'labelsVal')
            elif split == "test":
                image_dir = os.path.join(base_dir, 'imagesTs')
                label_dir = os.path.join(base_dir, 'labelsTs')
            else:
                raise ValueError(f"Unsupported split: {split}")

            if not os.path.exists(image_dir):
                raise ValueError(f"Image folder not found: {image_dir}")
            if not os.path.exists(label_dir):
                raise ValueError(f"Label folder not found: {label_dir}")

            self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.nii.gz')])

            if len(self.image_files) == 0:
                raise ValueError(f"No .nii.gz files found in {image_dir}.")

            self.sample_list = self.image_files
            self.image_dir = image_dir
            self.label_dir = label_dir

            if self.split == "train":
                self.img_aug = iaa.Sequential([
                    iaa.Affine(rotate=(-20, 20)),
                    iaa.Multiply((0.8, 1.2)),
                    iaa.GaussianBlur(sigma=(0.0, 1.0))
                ])
            else:
                self.img_aug = None

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        image = None
        label = None
        case_name = ""

        if self.use_preprocessed:
            npy_path = self.sample_list[idx]
            try:
                data = np.load(npy_path, allow_pickle=True).item()
                image = data['image']
                label = data['label']
            except Exception as e:
                print(f"❌ Failed to load {npy_path}: {e}")
                image = np.zeros((self.img_size, self.img_size), dtype=np.float32)
                label = np.zeros((self.img_size, self.img_size), dtype=np.int32)

            case_name = os.path.splitext(os.path.basename(npy_path))[0]

            if self.split == "train" and self.img_aug is not None:
                if image.ndim == 2:
                    image = image[..., np.newaxis]
                if label.ndim == 2:
                    label = label[..., np.newaxis]
                image, label = augment_seg(self.img_aug, image, label)
                image = image.squeeze()
                label = label.squeeze()

        else:
            volume_name = self.sample_list[idx]
            image_path = os.path.join(self.image_dir, volume_name)
            label_path = os.path.join(self.label_dir, volume_name)

            try:
                image_nii = nib.load(image_path)
                label_nii = nib.load(label_path)
                image = image_nii.get_fdata()
                label = label_nii.get_fdata()
            except Exception as e:
                print(f"⚠️ Failed to load NIfTI {volume_name}: {e}")
                image = np.zeros((self.img_size, self.img_size), dtype=np.float32)
                label = np.zeros((self.img_size, self.img_size), dtype=np.int32)
                return {
                    'image': torch.from_numpy(image[np.newaxis, ...]).float(),
                    'label': torch.from_numpy(label).long(),
                    'case_name': volume_name
                }

            slice_idx = image.shape[2] // 2
            image = image[:, :, slice_idx]
            label = label[:, :, slice_idx]
            case_name = os.path.splitext(os.path.splitext(volume_name)[0])[0]

            if self.split == "train" and self.img_aug is not None:
                image_in = image[..., np.newaxis]
                label_in = label[..., np.newaxis]
                image, label = augment_seg(self.img_aug, image_in, label_in)
                image = image.squeeze()
                label = label.squeeze()

        if image.ndim == 3:
            image = image.squeeze()
        if label.ndim == 3:
            label = label.squeeze()


        image = image.astype(np.float32)
        label = label.astype(np.int64)

        if image.shape[0] != self.img_size or image.shape[1] != self.img_size:
            zoom_h = self.img_size / image.shape[0]
            zoom_w = self.img_size / image.shape[1]
            image = ndimage.zoom(image, (zoom_h, zoom_w), order=1)
            label = ndimage.zoom(label, (zoom_h, zoom_w), order=0)

        image = image[np.newaxis, ...]

        return {
            'image': torch.from_numpy(image).float(),
            'label': torch.from_numpy(label).long(),
            'case_name': case_name
        }