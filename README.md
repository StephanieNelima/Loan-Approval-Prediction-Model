Loan Approval Prediction Model Documentation

Overview 

This project builds a binary classifier that predicts whether a loan application will be approved based on applicant and loan attributes. The notebook loads a training dataset, cleans and encodes it, trains a Support Vector Machine (SVM) with a linear kernel, and evaluates its accuracy on both training and test data.

Dependencies 

The notebook relies on numpy and pandas for data handling, seaborn for visualization, and scikit-learn (train_test_split, svm, accuracy_score) for model building and evaluation.

Data Source 

The dataset is read from a CSV file (train.csv) mounted from a kaggle dataset. It contains loan application records with the columns Loan_ID, Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area, and Loan_Status.

Data Preprocessing 


The notebook first inspects the data's shape, summary statistics, and missing values, then drops all rows containing missing values rather than imputing them. The target column Loan_Status is label-encoded from Y/N to 1/0. In the Dependents column, the category "3+" is replaced with the numeric value 4 so the whole column can be treated as numeric. Several categorical columns are then manually mapped to numbers: Married (Yes=1, No=0), Gender (Female=1, Male=0), Self_Employed (Yes=1, No=0), Property_Area (Rural=0, Urban=1, Semiurban=2), and Education (Graduate=1, Not Graduate=0).

Exploratory Visualization 


Before encoding, the notebook uses seaborn count plots to visually compare Loan_Status against Education, Married, and Gender, giving a quick sense of which categories skew toward approval or rejection.

Feature and Target Split 


The feature matrix X is created by dropping the identifier column Loan_ID and the target column Loan_Status from the dataframe. The target vector Y is the Loan_Status column. The data is then split into training and test sets with a 90/10 split (test_size=0.1), stratified on Y to preserve the class balance, using random_state=2 for reproducibility.

Model Training 


The classifier is a Support Vector Machine with a linear kernel (svm.SVC(kernel='linear')), fitted on X_train and Y_train.

Evaluation 


Model accuracy is measured with accuracy_score by comparing predictions against true labels on both the training set and the held-out test set. The notebook reports a training accuracy of approximately 77.3% and a test accuracy of 75%, indicating the model generalizes reasonably well with only a modest gap between the two, though the small dataset size after dropping missing values likely limits reliability.

Limitations and Possible Improvements


Dropping all rows with missing values discards data rather than preserving it through imputation, which shrinks an already small dataset. The categorical-to-numeric mappings are hardcoded and would break silently on unseen category values. No hyperparameter tuning or cross-validation is performed, and no confusion matrix or precision/recall breakdown is produced, so the 75% test accuracy figure is the only evaluation signal available. Trying imputation, one-hot encoding, cross-validation, and alternative classifiers (such as logistic regression or a tree-based model) would strengthen the analysis.
