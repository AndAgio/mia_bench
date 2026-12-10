"""Tiny ImageNet: 200 ImageNet classes, in 64x64 images."""
import os
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import requests
import zipfile
import shutil


class TinyImageNet(Dataset):
    """Tiny ImageNet's training or validation set, downloaded from Stanford's CS231n site if missing.

    Classes are numbered in the sorted order of their WordNet ids, and training images in the sorted order of their
    file names, so that every machine gives each sample the same label and original index.
    """
    URL = 'https://cs231n.stanford.edu/tiny-imagenet-200.zip'

    def __init__(self, root='data/tiny-imagenet-200', train=True, transform=None, download=True):
        """
        Args:
            root (string): Directory with all the images.
            train (bool): If True, creates dataset from training set, otherwise from validation set.
            transform (callable, optional): Optional transform to be applied on a sample.
            download (bool): If True, downloads the dataset if it is not found; otherwise a missing dataset raises.
        """
        self.root_dir = root
        self.train = train
        self.transform = transform
      
        if self.train:
            self.image_folder = os.path.join(self.root_dir, 'train')
        else:
            self.image_folder = os.path.join(self.root_dir, 'val/images')

        if not os.path.exists(self.image_folder):
            if not download:
                raise FileNotFoundError(f'Tiny ImageNet was not found in {self.root_dir}: pass download=True, or run '
                                        f'python -m src.data tinyimagenet.')
            self.download_file()
            self.unzip_file()

        # Both splits number the classes from the training folders, whichever split is built first.
        train_folder = os.path.join(self.root_dir, 'train')
        wordnet_ids = sorted(name for name in os.listdir(train_folder)
                             if os.path.isdir(os.path.join(train_folder, name)))
        self.wordnet_to_idx = {wordnet_id: class_id for class_id, wordnet_id in enumerate(wordnet_ids)}

        self.data = []
        self.targets = []

        if self.train:
            # Load training data
            for wordnet_id in wordnet_ids:
                class_path = os.path.join(self.image_folder, wordnet_id, 'images')
                for image in sorted(name for name in os.listdir(class_path) if not name.startswith('.')):
                    self.data.append(os.path.join(class_path, image))
                    self.targets.append(self.wordnet_to_idx[wordnet_id])
        else:
            # Load validation data, in the order of its annotations file
            with open(os.path.join(self.root_dir, 'val/val_annotations.txt')) as f:
                for line in f:
                    split_line = line.split()
                    image_name = split_line[0]
                    wordnet_id = split_line[1]
                    self.data.append(os.path.join(self.image_folder, image_name))
                    self.targets.append(self.wordnet_to_idx[wordnet_id])

        self.data = np.array(self.data)

    def download_file(self):
        """Download the dataset's archive into the root folder, raising if the download fails.

        The archive is written under a temporary name and renamed once complete, so that an interrupted download does
        not leave a partial archive behind.
        """
        os.makedirs(self.root_dir, exist_ok=True)
        file_path = os.path.join(self.root_dir, self.URL.split('/')[-1])
        partial_path = file_path + '.part'
        print("Downloading Tiny ImageNet to", os.path.abspath(file_path))
        with requests.get(self.URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(partial_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
        os.replace(partial_path, file_path)

    def unzip_file(self):
        """Extract the archive into the root folder, and delete it."""
        print('Unzipping...')
        with zipfile.ZipFile(os.path.join(self.root_dir, 'tiny-imagenet-200.zip'), 'r') as zip_ref:
            zip_ref.extractall(self.root_dir)
        os.remove(os.path.join(self.root_dir, 'tiny-imagenet-200.zip'))
        print('Moving files around...')
        stuff_to_move = os.listdir(os.path.join(self.root_dir, 'tiny-imagenet-200'))
        for to_move in stuff_to_move:
            src = os.path.join(self.root_dir, 'tiny-imagenet-200', to_move)
            dst = os.path.join(self.root_dir, to_move)
            print('Moving file {} from {} to {}...'.format(to_move, src, dst))
            shutil.move(src, dst)
        print('Deleting old tiny-imagenet-200 folder...')
        os.rmdir(os.path.join(self.root_dir, 'tiny-imagenet-200'))

    def __len__(self):
        """Return the number of samples."""
        return len(self.targets)

    def __getitem__(self, idx):
        """Return sample idx and its label."""
        #image = Image.fromarray(self.data[idx])
        img_path = self.data[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.targets[idx]

        if self.transform:
            image = self.transform(image)

        return image, label
    

