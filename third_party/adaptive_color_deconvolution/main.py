"""
An example for histological images color normalization based on the adaptive color deconvolution as described in the paper:
https://github.com/Zhengyushan/adaptive_color_deconvolution

Yushan Zheng, Zhiguo Jiang, Haopeng Zhang, Fengying Xie, Jun Shi, and Chenghai Xue.
Adaptive Color Deconvolution for Histological WSI Normalization.
Computer Methods and Programs in Biomedicine, v170 (2019) pp.107-120.

"""
import os
import cv2
import numpy as np

from stain_normalizer import StainNormalizer

# disable GPU
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

source_image_dir = 'F:/nonlinear_physc/imgs/ori'
template_dir = 'F:/nonlinear_physc/imgs/ref'
result_dir = 'F:/nonlinear_physc/imgs/results_new/ACD'
image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

# load template images
template_list = os.listdir(template_dir)
temp_images = np.asarray([cv2.imread(os.path.join(template_dir, name)) for name in template_list])

# extract the stain parameters of the template slide
normalizer = StainNormalizer()
normalizer.fit(temp_images[:,:,:,[2,1,0]]) #BGR2RGB

if not os.path.exists(result_dir):
    os.makedirs(result_dir)

# normalization
image_list = [
    name for name in os.listdir(source_image_dir)
    if name.lower().endswith(image_extensions)
]
for name in image_list:
    print('normalize image', name)
    image_path = os.path.join(source_image_dir, name)
    image = cv2.imread(image_path)
    if image is None:
        print('skip unreadable image', image_path)
        continue

    images = np.asarray([image])
    image_stem = os.path.splitext(name)[0]

    ## color transform
    results = normalizer.transform(images[:,:,:,[2,1,0]]) #BGR2RGB
    for i, result in enumerate(results):
        cv2.imwrite(os.path.join(result_dir, name), result[:,:,[2,1,0]]) #RGB2BGR
