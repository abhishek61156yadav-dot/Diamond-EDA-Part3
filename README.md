Diamond Advanced Modeling - Part 3

Project Overview

This project is the third part of my Diamonds Machine Learning assignment. In this part, I worked on advanced machine learning models, ensemble techniques, hyperparameter tuning, feature importance analysis, model serialization, and performance comparison.

The main goal of this project was to compare different machine learning models and find which one performs better for diamond price classification. इस भाग में मैंने केवल model accuracy ही नहीं बल्कि model stability पर भी ध्यान दिया है।

---

Dataset

- Dataset: Diamonds Dataset
- Total Records: 53,794
- Features: 9
- Target Variable: Price (converted into binary classes using the median price)

Class Labels:

- Class 0: Price ≤ Median Price
- Class 1: Price > Median Price

---

Models Used

- Logistic Regression
- Decision Tree (Default)
- Controlled Decision Tree
- Decision Tree (Gini)
- Decision Tree (Entropy)
- Random Forest
- Gradient Boosting

---

Decision Tree Comparison

Default Decision Tree

- Training Accuracy: 0.9999
- Testing Accuracy: 0.9737

The default Decision Tree achieved almost perfect training accuracy, but the testing accuracy was comparatively lower. This indicates overfitting because the model tries to learn almost every pattern from the training data.

Controlled Decision Tree

Parameters Used:

- max_depth = 5
- min_samples_split = 20

Results:

- Training Accuracy: 0.9720
- Testing Accuracy: 0.9710

After controlling the tree depth, the gap between training and testing accuracy became much smaller. इससे यह समझ में आया कि tree complexity को control करने से overfitting कम होती है।

---

Gini vs Entropy

Gini Formula

Gini = 1 − Σ(pi²)

Entropy Formula

Entropy = −Σ(pi log₂(pi))

A node having Gini = 0 means all samples belong to only one class.

Results:

- Gini Accuracy: 0.9710
- Entropy Accuracy: 0.9602

---

Random Forest Results

Training Accuracy: 0.9894

Testing Accuracy: 0.9796

ROC-AUC Score: 0.9985

Top 5 Important Features

Feature| Importance
y| 0.384645
x| 0.211499
carat| 0.198977
z| 0.120923
clarity| 0.037944

Random Forest calculates feature importance based on the average reduction in Gini impurity across all decision trees. Unlike Linear Regression coefficients, feature importance tells us how useful a feature is while making tree splits.

Bagging Concept

Random Forest uses bootstrap sampling, where every tree is trained using a different random sample of the dataset. During every split, only a random subset of features is considered. This process reduces variance and generally produces a more stable model than a single Decision Tree.

---

Gradient Boosting

Training Accuracy: 0.9807

Testing Accuracy: 0.9785

ROC-AUC Score: 0.9984

Gradient Boosting also performed very well and produced results very close to Random Forest.

---

Feature Ablation Study

Removed Features:

- table
- cut
- depth
- color
- clarity

Results:

- Full Model AUC: 0.9985
- Reduced Model AUC: 0.9918

Removing these five features caused a small reduction in model performance. मेरे अनुसार इसका मतलब है कि low importance वाले features भी कुछ useful information provide कर रहे थे। Therefore, removing them makes the model simpler but slightly reduces prediction performance.

---

Cross Validation Results

Model| Mean AUC| Std AUC
Logistic Regression| 0.9975| 0.0001
Decision Tree| 0.9956| 0.0007
Random Forest| 0.9985| 0.0002
Gradient Boosting| 0.9985| 0.0002

Cross-validation provides a more reliable estimate because every sample gets a chance to be used for both training and validation. इस वजह से model performance को बेहतर तरीके से evaluate किया जा सकता है।

---

Hyperparameter Tuning

Pipeline Used:

- SimpleImputer
- StandardScaler
- RandomForestClassifier

Best Parameters:

- n_estimators = 200
- max_depth = None
- min_samples_leaf = 5

Best Cross Validation AUC:

0.9986

Total Model Fits:

18 parameter combinations × 5 folds = 90 model fits

Grid Search checks every possible parameter combination, while Randomized Search checks only a subset of combinations and is usually faster.

---

Manual Learning Curve

Training Fraction| Training AUC| Test AUC
20%| 0.999514| 0.998019
40%| 0.999578| 0.998340
60%| 0.999584| 0.998429
80%| 0.999587| 0.998504
100%| 0.999596| 0.998526

Training AUC remained consistently high, while Test AUC gradually improved as more training data was added. इससे लगता है कि थोड़ा और quality data मिलने पर model में हल्का improvement अभी भी संभव है।

---

Model Serialization

The best pipeline was saved successfully as best_model.pkl using Joblib.

The saved model was loaded again successfully and tested on sample records without any errors.

---

Final Model Comparison

Model| Test ROC-AUC
Logistic Regression| 0.9975
Decision Tree| 0.9956
Random Forest| 0.9985
Gradient Boosting| 0.9984

---

Final Conclusion

Among all the models used in this project, Random Forest gave the best overall performance. It achieved the highest ROC-AUC and also produced stable cross-validation results.

मेरे experiments के आधार पर, I would recommend the Random Forest model because it provides an excellent balance between prediction accuracy and model stability. This project also helped me understand how ensemble models, hyperparameter tuning, and model evaluation improve machine learning performance.
