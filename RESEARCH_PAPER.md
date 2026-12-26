# A CLIP-Based Image Recognition System for Omani Cuisine

## Abstract

This paper presents a prototype system for recognizing Omani and Oman-style dishes from digital photographs. A broad curated dataset was combined and filtered, and a focused dataset was selected using validation performance and image counts to retain 10 vegetarian and 10 non-vegetarian classes. The focused dataset contains 990 images. The system uses the OpenAI CLIP ViT-B/16 encoder to extract image features and trains a linear classifier on those features. Validation and test accuracies reached 85.15% and 79.90%, respectively, while macro accuracies were 85.14% and 75.80%. The results show that transfer learning can support regional food recognition with limited data, although class filtering and dependence on source datasets limit the conclusions.

**Keywords:** Omani cuisine, food image classification, CLIP, transfer learning, computer vision, cultural heritage

## 1. Introduction

Food recognition systems can support digital cultural documentation, recipe discovery, restaurant applications, and educational tools. Omani cuisine contains visually diverse dishes, and many classes have few available images. This project investigates whether a pre-trained vision-language model can classify a limited collection of Omani dishes without end-to-end training of a deep neural network.

The objectives are to:

1. construct a cleaned and curated dataset;
2. train a dish classifier using CLIP image features;
3. evaluate accuracy using separate validation and test splits; and
4. deploy a simple Streamlit application for image upload and prediction.

## 2. Related Approach

CLIP learns image representations from large-scale image-text supervision and provides transferable features for downstream tasks. In this project, the pre-trained model remains frozen, and only a linear classification layer is trained. This transfer-learning approach is suitable for a small dataset because it avoids the large computational cost and image requirements of training a deep vision model from random initialization.

## 3. Dataset

### 3.1 Collection and Combination

The initial combined dataset contained 1,625 raw images across 73 classes. Combination required exact folder-name matching within the vegetarian or non-vegetarian category. Corrupt and exact-duplicate images were removed. This produced 1,562 usable images and 63 removed duplicates.

### 3.2 Curation

Classes with fewer than 15 images were excluded, and four manually identified unsuitable images were removed. The broad curated dataset contained 1,304 images across 33 classes. A focused set retained 15 classes with at least 75% per-class validation accuracy, then included five additional classes based on validation performance and class image counts to balance category coverage. The final dataset contains 990 images across 20 classes: 10 non-vegetarian and 10 vegetarian.

Class selection used validation results only; the test set was not used to select these classes. The expanded class set supports broader dish recognition, though its held-out macro accuracy is lower than the earlier 15-class model.

### 3.4 Additional Training-Image Experiment

An optional set of 48 images was selected from the MENA-150 training partition: 13 Harees Oman images, 15 Machboos Laham images, and 20 Omani Halwa images. The images were visually reviewed and mapped to the corresponding classes in the current dataset. They are licensed as part of MENA-150 under CC BY 4.0, with source details recorded in a provenance manifest. The MENA-150 testing partition was not used.

### 3.3 Dataset Leakage Controls

Exact duplicate images were identified across class names and within classes. A conflicting duplicate was excluded to prevent a single image from receiving contradictory labels or appearing in multiple splits.

## 4. Methodology

### 4.1 Feature Extraction

Each RGB image was converted using the CLIP ViT-B/16 preprocessing pipeline and encoded by the frozen CLIP image encoder. The resulting features were normalized and used as inputs to a linear classifier.

### 4.2 Training and Split Design

A deterministic seed of 42 was used for shuffling and splitting. Each class was divided into training, validation, and test subsets. The test set was withheld from class-weighting and epoch selection. Validation candidates compared no weighting, inverse-square-root weighting, and inverse-frequency weighting. In the additional-image experiment, only the training partition was augmented; the validation and test samples were kept fixed.

The linear classifier was trained with cross-entropy loss, AdamW, a learning rate of 0.01, weight decay of 0.01, and up to 100 epochs. The validation results selected no class weighting at epoch 32.

### 4.3 Evaluation

Overall accuracy and macro accuracy were reported. Macro accuracy gives every retained class equal importance, whereas overall accuracy is influenced by classes with more test images.

## 5. Experimental Results

| Partition | Images | Accuracy | Macro Accuracy |
|---|---:|---:|---:|
| Validation | 101 | 85.15% | 85.14% |
| Test | 199 | 79.90% | 75.80% |

The validation and test results show a performance gap, and the 4.10 percentage-point difference between overall and macro test accuracy indicates uneven performance across the retained classes. Expanding from 15 to 20 dishes increased recognition coverage but reduced measured macro accuracy from the earlier run.

### 5.1 Additional-Image Experiment

| Training data | Validation macro accuracy | Test accuracy | Test macro accuracy |
|---|---:|---:|---:|
| Original training set (selected model) | 85.14% | 79.90% | 75.80% |
| Plus 48 MENA-150 images | 83.26% | 78.90% | 72.10% |

Adding images did not improve performance in this experiment. The model trained without the added images remains the selected model. This result illustrates that additional data can introduce domain differences or label noise and does not automatically increase accuracy.

### 5.2 System Output

The Streamlit application displays:

- the highest-confidence dish name;
- a vegetarian or non-vegetarian label;
- alternate predictions;
- recipe information when available.

The application does not treat output scores as calibrated probabilities or perform visual ingredient detection.

## 6. Discussion

The transfer-learning approach is effective relative to training a deep model from a small collection. It also keeps training practical and reproducible. However, visually similar rice dishes, breads, sweets, and curry-style foods can be difficult to distinguish.

The test set is held out from weighting and epoch selection but is not independent from the collection used for training. Therefore, the 79.90% test accuracy should not be interpreted as real-world accuracy. An external dataset containing restaurants, different devices, varying lighting, occlusion, and regional presentation styles is needed.

## 7. Limitations and Future Work

Future work should collect more images per class and establish a separate external test dataset. Additional methods include more robust duplicate detection, uncertainty estimation, calibrated probabilities, cross-validation, class-balanced sampling, and comparison with fine-tuned convolutional or vision-transformer models. Recipe details should remain separate from visual predictions, and allergen claims require expert verification.

## 8. Conclusion

This project developed an end-to-end Omani cuisine recognition prototype using CLIP transfer learning. After duplicate removal and validation-based class selection, the balanced 20-class model achieved 79.90% test accuracy and 75.80% test macro accuracy. The expanded model covers more dishes, but larger and independently collected datasets are necessary to improve and reliably measure performance.

## References

- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... and Sutskever, I. (2021). *Learning Transferable Visual Models From Natural Language Supervision.* arXiv:2103.00020.
- OpenCLIP project: https://github.com/mlfoundations/open_clip
- Streamlit documentation: https://docs.streamlit.io/
- Gilal, N. U., et al. (2024). *MENA-150 Culinary Dataset*. Zenodo. https://doi.org/10.5281/zenodo.10646737
