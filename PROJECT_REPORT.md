# Omani Cuisine AI: Project Report

## 1. Introduction

Omani Cuisine AI is a food-image recognition system that identifies 20 selected Omani and Oman-style dishes from a photograph. It combines a pre-trained CLIP image encoder, a trained linear classifier, a Streamlit web interface, and a recipe catalog containing 62 entries. The system shows the predicted dish, its vegetarian or non-vegetarian category, alternate predictions, and available recipe information.

## 2. Objectives

- Build a usable image classifier for regional and traditional dishes.
- Combine existing project images with a supplied image collection.
- Remove duplicate, corrupt, and visually unsuitable images.
- Evaluate the classifier without using the test set for model selection.
- Provide a simple web interface for users to upload an image.

## 3. Dataset Preparation

The combination stage processed 1,625 raw images and 73 dish classes. The usable combined dataset contained 1,562 images. Curation first retained 33 classes with at least 15 images and excluded unsuitable images. The focused dataset retained strong classes and added dishes selected using validation performance and image counts to ensure equal category representation. The final dataset contains 990 images across 20 classes:

- 10 non-vegetarian classes
- 10 vegetarian classes

## 4. Model and Implementation

The model uses the pre-trained OpenAI CLIP ViT-B/16 image encoder to convert each image into numerical features. A linear classifier is trained on these features. Training used a deterministic seed of 42 and a maximum of 100 epochs. Validation accuracy and macro accuracy were used to select class weighting and epoch count. The selected configuration used no class weighting and stopped at epoch 32.

The application was developed with Python and Streamlit. It supports image upload, preprocessing, top prediction display, alternative matches, dish categories, and recipe lookup.

## 5. Results

The model achieved:

| Evaluation | Accuracy | Macro accuracy |
|---|---:|---:|
| Validation (101 images) | 85.15% | 85.14% |
| Held-out test (199 images) | 79.90% | 75.80% |

The validation and test accuracies are close, suggesting that the selected model generalizes consistently within the supplied dataset. However, the test images came from the same source collections as the training data, so these scores do not demonstrate performance on independent real-world photographs.

## 6. Additional Image Experiment

An optional set of 48 visually reviewed and attributed training images from the [MENA-150 dataset](https://doi.org/10.5281/zenodo.10646737) was prepared for three matching dish classes: Omani Harees (13), Omani Majboos (15), and Omani Halwa (20). The images came from that dataset's training partition and were added only to model training; the original validation and test sets remained unchanged.

In this experiment, validation macro accuracy fell from 85.14% to 83.26%, and test macro accuracy fell from 75.80% to 72.10%. Therefore, the deployed model remains trained without these additional images. The curated additions and their provenance are retained for future review and experiments.

## 6. System Benefits

- Provides a practical interface for Omani dish recognition.
- Supports both vegetarian and non-vegetarian classification.
- Uses documented dataset curation and provenance.
- Avoids using the test set during model selection.
- Displays alternate matches when visually similar dishes are difficult to distinguish.

## 7. Limitations

- The dataset is small and highly imbalanced between classes.
- Several dishes have fewer than 25 images.
- Visually similar dishes can be confused.
- A model score is a relative ranking, not a calibrated probability.
- Recipe ingredients are catalog information and should not be interpreted as ingredients detected in the image.
- Allergy information is not verified and must not be inferred from predictions.
- There is no independent external test dataset.

## 8. Future Improvements

- Add more verified photographs for every class and review their source-domain differences.
- Use an independent, geographically diverse test set.
- Improve dish-specific labels and resolve visually ambiguous classes.
- Fine-tune the model or compare additional architectures.
- Include calibrated confidence scores and uncertainty indicators.
- Add multilingual support and verified allergen information.
- Validate the system with users and domain experts.

## 9. Conclusion

The project demonstrates an end-to-end Omani cuisine recognition workflow, from image collection and data curation to CLIP feature extraction, classifier training, evaluation, and web deployment. The balanced 20-dish model achieved 79.90% held-out test accuracy and 75.80% test macro accuracy. The additional-image experiment did not improve these metrics, showing that accurate labels and matching image domains matter more than image count alone. Larger datasets and independent evaluation are still required before real-world or food-safety use.
