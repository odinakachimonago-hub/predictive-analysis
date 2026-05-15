#!/usr/bin/env python
# coding: utf-8

# In[41]:


#Data preparation or Understanding is an important step in machine learning.In other to build a model that makes good predictions, a good understanding of the 
#nature of the intended data is curcial. Basic steps might include, general knowledge of the structure of the raw data, nature of the variable(presence of missing values, duplicates)
#distribution of the variables(Numerical and Categorical). Looking out for errors made mostly during data collection and making corrections using certain python commands. 

#A look at the data shows that it is enough, well formatted, contains variables that can act as good predictors in other to build a good model.
#However, certains errors were spotted, the distribution of the categorical features shows that certain values were in minority and majority, 
#Flat and wide variables such as 'ID',"conn_tr" got deleted from the set as the goal is to find patterns.
#FOR COUNTRY, uk had the majority, other countries were removed in other avoid making the model harder to construct without adding value to it.
#FOR job, education, has_tv_package, which had minority values, the minority values got removedin other avoid making the model harder to construct without adding value to it 
#The distribution of age shows that it might contain outliers but was left in the dataset since we have the column retired.

#The target variable "new_contract_this_campaign" is skewed to towards the outcome "no", to balance it a random subset of overrepresented values so
#the data becomes evenly split


# In[42]:


import pandas as pd
import numpy as np
import warnings
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from xgboost import plot_tree
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score


# remember to change this path if you've saved the data somewhere else
df=pd.read_csv("stircom.csv")
#df[0:1000:100]


# In[43]:


df.shape


# In[44]:


#So the first thing that we need to define is a holdout test set. This is a sample of data that is set aside and not used in any of the
#fitting of the model for the purpose of evaluating the model's ability to generalize to unseen data.


# In[45]:


#f the fitting of the model for the purpose of evaluating the model's 
#ability to generalize to unseen data. So this is meant to simulate how the model will perform in real world scenarios.
#So this is the entire point of building these models; to generalize and say something about the world.


# In[46]:


#Now given that concept of a holdout test set. Hold that in the back of your mind for just a minute.
#We'll be primarily be using K-Fold Cross Validation to evaluate our models. In this process the full data set is k-subsets and the holdout method is repeated k times. That is, in each iteration one of the k-subsets is treated as the holdout test set and the other k-1 subsets are put together to train the model. The purpose is that this gives you a little bit more robust read on the performance of the model rather than just having one single hold out test set for the model to be evaluated on.
#Now you have K test sets and k evaluation metrics to understand the potential performance outcomes


# In[47]:


df_copy = df.copy()
df_train = df_copy.sample(frac=0.80, random_state=0)
df_test = df_copy.drop(df_train.index)


# In[48]:


df_train.dtypes
df_train.count()
df_train.isnull().sum()
df_train.duplicated()
df_train.shape
#df_train.describe(include="all")


# In[49]:


#df_train.select_dtypes(include=object) #this will list the non-numeric columns


# In[50]:


display(df_train.corr())


# In[51]:




df_train['current_balance'] = np.where(df_train['current_balance'] < 30, 0, 1)


# In[52]:


df_train['ID'] = df_train.index + 1


# In[53]:


df_train


# In[54]:


#df_train.select_dtypes(include=object)

# import matplot lib (library to do the plotting)
import matplotlib.pyplot as plt

# this will repeat the following steps for each column of type "object"
# that is, the non-numeric columns
# each time around, the column we're looking at is stored in "col"
for col in df_train.select_dtypes(include=object).columns: 
    # print the name of the column
    print(col)
    
    # df[col].value_counts() gives us a pandas "series" which shows the count of each value
    # appearing in the column. Read about pandas series here:
    # https://pandas.pydata.org/pandas-docs/stable/reference/series.html
    # "series" gives us a function "plot()" that will make a plot of the values in the series
    df_train[col].value_counts().plot(kind='bar')
    
    # display the plot
    plt.show()


# In[55]:


df_train.hist(figsize = (15,20))


# In[56]:


#Is there an obvious trend or a shape to the distribution?
#Are any of the variables following a normal or uniform distribution?
#Given the trend, might this variable be suitable for modelling? (there are no right/wrong answers to this question at this stage)
#For numeric variables, try changing the number of bins or the bin width: too many or too few bins and it might be hard to see the trend, so where is the ideal number? Think about this especially for the Age variable. (you'll need to look up how to do this. hint: as a starter, look at the Pandas documentation here )
#Can you see anything else odd or noteworthy about the variables?


# In[57]:


warnings.filterwarnings('ignore')
plt.figure(figsize=(16,5))
#plt.subplot(1,2,1)
#sns.distplot(df_train['age'])
#df_train['age'].boxplot
plt.subplot(1,2,2)
sns.distplot(df_train['this_campaign'])
#plt.subplot(1,2,1)
#sns.distplot(df_train['last_contact_this_campaign_day'])
#plt.subplot(1,2,2)
#sns.distplot(df_train['days_since_last_contact_previous_campaign'])
plt.show()


# In[58]:


df_clean = df_train.copy()
# choose the rows we want to keep
df_clean = df_clean[(df_clean.country=="UK")]
# this is needed so the row numbers are still in sequence
df_clean.reset_index(drop=True)
df_clean['country'].value_counts().plot(kind='bar')


# In[59]:


# choose the rows we want to keep
df_clean = df_clean[(df_clean.has_tv_package!="n")]
# this is needed so the row numbers are still in sequence
df_clean.reset_index(drop=True)
df_clean['has_tv_package'].value_counts().plot(kind='bar')


# In[60]:


# choose the rows we want to keep
df_clean = df_clean[(df_clean.job!="unknown")]
# this is needed so the row numbers are still in sequence
df_clean.reset_index(drop=True)
df_clean['job'].value_counts().plot(kind='bar')


# In[61]:


# choose the rows we want to keep
df_clean = df_clean[(df_clean.education!="unknown")]
# this is needed so the row numbers are still in sequence
df_clean.reset_index(drop=True)
df_clean['education'].value_counts().plot(kind='bar')


# In[62]:


# choose the rows we want to keep
#df_clean = df_clean[(df_clean.last_contact!="cell")]
# this is needed so the row numbers are still in sequence
#df_clean.reset_index(drop=True)
#df_clean['last_contact'].value_counts().plot(kind='bar')


# In[63]:


# we can use a dictionary to set up the mapping...
df_clean['last_contact'] = df_clean['last_contact'].replace({'cell':'cellular'})
df_clean.reset_index(drop=True)
df_clean['last_contact'].value_counts().plot(kind='bar')


# In[64]:


# we can use a dictionary to set up the mapping...
#df_clean['outcome_previous_campaign'] = df_clean['outcome_previous_campaign'].replace({'other':'unknown'})
# just to check it's worked...
#df_clean['outcome_previous_campaign'].value_counts().plot(kind='bar')


# In[65]:


#The target variable "new_contract_this_campaign" is skewed to towards the outcome "no", to balance it a random subset of overrepresented values so
#the data becomes evenly split


# In[66]:


#df_clean = df_clean[(df_clean.job!="unknown")]

df_clean['this_campaign'] = np.log(df_clean['this_campaign'])
warnings.filterwarnings('ignore')
plt.figure(figsize=(16,5))
plt.subplot(1,2,1)
sns.distplot(df_clean['this_campaign'])


# In[ ]:





# In[67]:


g = df_clean.groupby('new_contract_this_campaign')

df_clean = pd.DataFrame(g.apply(lambda x: x.sample(g.size().min()))).reset_index(drop=True)
df_clean['new_contract_this_campaign'].value_counts().plot(kind='bar')


# In[68]:


#selected_features = ['age', 'country', 'job', 'housing','married','last_contact_this_campaign_day','has_tv_package',
                     #'last_contact_this_campaign_month','outcome_previous_campaign','new_contract_this_campaign']


# In[69]:


# define the list of features to keep
selected_features = ['age', 'job', 'housing', 'education', 'has_tv_package','married','arrears', 'last_contact', 'current_balance', 'this_campaign', 'last_contact_this_campaign_day',
                     'last_contact_this_campaign_month','outcome_previous_campaign','new_contract_this_campaign']


# In[70]:


# update the data frame
df_clean = df_clean[selected_features]
df_clean.shape


# In[71]:


#columns = df_clean.columns.unique
#columns


# In[72]:


# import matplot lib (library to do the plotting)
import matplotlib.pyplot as plt

# this will repeat the following steps for each column of type "object"
# that is, the non-numeric columns
# each time around, the column we're looking at is stored in "col"
for col in df_clean.select_dtypes(include=object).columns: 
    # print the name of the column
    print(col)
    
    # df[col].value_counts() gives us a pandas "series" which shows the count of each value
    # appearing in the column. Read about pandas series here:
    # https://pandas.pydata.org/pandas-docs/stable/reference/series.html
    # "series" gives us a function "plot()" that will make a plot of the values in the series
    df_clean[col].value_counts().plot(kind='bar')
    
    # display the plot
    plt.show()


# In[73]:


# encode variables
df_clean = pd.get_dummies(df_clean, prefix_sep='_', drop_first=True)


# In[74]:


#df_clean['age'].skew()


# In[75]:


#df_clean['this_campaign'].skew()


# In[76]:


df_clean.hist(figsize = (15,20))


# In[ ]:





# In[77]:


df_clean.shape


# In[78]:


#Logic Regression
#Categorical output or Binary variable 
#the probability of one input


# In[79]:


targetName='new_contract_this_campaign_yes'
featureNames=df_clean.columns[df_clean.columns != targetName]
X = df_clean[featureNames]
y = df_clean[targetName]


# In[80]:


y.shape


# In[81]:


y[4::4]


# In[82]:


#X_train, X_validation, y_train, y_validation = train_test_split(X, y, test_size=0.3, random_state=11)


# In[83]:


# normalise
#from sklearn.preprocessing import MinMaxScaler

#mm_scaler = MinMaxScaler()
#X = pd.DataFrame(mm_scaler.fit_transform(X), columns=X.columns)


# In[84]:


from sklearn.model_selection import train_test_split
X_train, X_validation, y_train, y_validation = train_test_split(X, y, test_size=0.2, random_state=42)
#Split the train data to obtain validation set
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[85]:


# Preprocess data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
# Fit on training set only.
scaler.fit(X_train)
# Apply transform to both the training set and the test set.
X_train = scaler.transform(X_train)
X_validation = scaler.transform(X_validation)


# In[86]:


from sklearn import decomposition
pc = decomposition.PCA()
iris_pca = pc.fit_transform(X)

pc.explained_variance_ratio_


# In[87]:


pc.explained_variance_ratio_.sum()


# In[88]:


comps = pd.DataFrame(pc.components_)
comps


# In[89]:


import seaborn as sb
sb.heatmap(comps, cmap="Blues")


# In[90]:


# Import the PCA toolkit
from sklearn.decomposition import PCA

# Calculate the first 10 principal components
numb_PC = 11
pca = PCA(n_components=numb_PC)
X_train_PCA = pca.fit_transform(X_train)


# In[91]:


# How much variance is explained by each variance?
explained_variance =pca.explained_variance_ratio_
print(explained_variance)


# In[92]:


pca.explained_variance_ratio_.sum()


# In[93]:


com = pd.DataFrame(pca.components_,)
com


# In[94]:


import seaborn as sb
sb.heatmap(com, cmap="Blues")


# In[95]:


from matplotlib import pyplot
from numpy import arange
from matplotlib import pyplot
# Plot the variance
pyplot.plot(arange(1, numb_PC+1), explained_variance)
pyplot.show() 


# In[96]:


# Import the classifiers
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier 
from sklearn.neural_network import MLPClassifier
import time


# We will be testing a few classifiers, so making a function will help keep our code clean
def testClassifier(model, training_data, testing_data):    
    model.fit(training_data, y_train)    
    model_pred = model.predict(testing_data)
    model_score = round(sum(model_pred == y_validation)/len(y_validation),4)
    return model_score

def testAllClassifier(training_data, testing_data):
    # Get a time stamp so we can see how long it takes
    start_time = time.perf_counter()
    
    # Test using a MLP
    mlp_model = MLPClassifier(max_iter=2000)
    mlp_score = testClassifier(mlp_model, training_data, testing_data)
    # Test using a k-NN
    knn_model = LogisticRegression()
    knn_score = testClassifier(knn_model, training_data, testing_data)
    # Test using a Decision Tree
    tree_model = DecisionTreeClassifier()
    tree_score = testClassifier(tree_model, training_data, testing_data) 
    
    # Calculate the total time taken to train and test all of the classifiers
    time_elapsed = time.perf_counter()-start_time
    
    return [mlp_score, knn_score, tree_score, time_elapsed]


# In[97]:


# Start by testing the entire, untransformed training and testing data
classifier_scores = testAllClassifier(X_train, X_validation)
print("Trained on full dataset X:", "MLP:", str(classifier_scores[0]),"lg:", str(classifier_scores[1]),"Tree:", str(classifier_scores[2]),"  (Time elapsed:", str(classifier_scores[2]),")")


# In[98]:


for i in range(1,10):
    pca = PCA(n_components=i)
    X_train_PCA = pca.fit_transform(X_train)
    X_test_PCA = pca.transform(X_validation)
    
    classifier_scores = testAllClassifier(X_train_PCA, X_test_PCA)
    print("Trained on", i, "principal components:", "MLP:", str(classifier_scores[0]),"LG:", str(classifier_scores[1]),"Tree:", str(classifier_scores[2]),"   (Time elapsed:", str(classifier_scores[2]),")")


# In[99]:


from sklearn.neural_network import MLPClassifier
#Fit a logistic regression model with l2 regularisation
#log_reg = LogisticRegression(solver='liblinear', penalty = 'l2')

neural = MLPClassifier( activation = 'relu', alpha = 0.001, hidden_layer_sizes = 10, solver = 'adam')
neauralfit = neural.fit(X_train, y_train)
score = np.mean(cross_val_score(neural, X_train, y_train, cv=5, scoring='accuracy'))
score


# In[100]:


X.shape
#y.shape


# In[101]:


# make the train/test split again so the training data is 0.8 of the full set...
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# now, compute scores for the 5 folds...
# remember, this makes 5 seperate models, and tests them each on a different 0.2 of the data set.
# the scores for these tests are returned in a list.
from sklearn.model_selection import cross_val_score

scor = cross_val_score(neural, X_train, y_train, cv=5, scoring='accuracy')
print(scor)
print(scor.mean())


# In[66]:


from sklearn.metrics import confusion_matrix
y_predict = neural.predict(X_validation)
confusion_matrix(y_validation, y_predict)


# In[67]:


test_accuracy = accuracy_score(y_validation, y_predict)
cv_accuracy = np.mean(cross_val_score(neural, X_train, y_train, cv=5))
print(cv_accuracy)
print(test_accuracy)


# In[68]:


print(classification_report(y_validation, y_predict))


# In[69]:


import matplotlib.pyplot as plt
from sklearn import datasets, metrics, model_selection, svm

nl = metrics.confusion_matrix(y_validation, neural.predict(X_validation))

plt.figure(figsize=(7,7))
sns.heatmap(nl, annot=True,
            fmt=".0f",
            linewidths=.5,
            square = True,
            cmap = 'Greens');
plt.ylabel('Actual label', fontsize = 15);
plt.xlabel('Predicted label', fontsize = 15);
plt.title('Accuracy Score: {}'.format(scor), size = 15);
plt.tick_params(labelsize= 15)


# In[70]:


metrics.plot_roc_curve(neural, X_validation, y_validation)
plt.show()


# In[52]:


# objective function
#def objective(x):
#    return round((x+.2)**2,2)
#objective(10)


# In[1]:


def objective(x):
    return max(0.0, x)
objective(10)


# In[71]:


#Fit a logistic regression model with l2 regularisation
#log_reg = LogisticRegression(solver='liblinear', penalty = 'l2')

log_reg = LogisticRegression(C = 0.005, penalty = 'l2', solver = 'liblinear')
log_reg.fit(X_train, y_train)


# In[72]:


#Run random forest through cross-validation
#k-fold will facilate the spilting of the full data set into subsets 
#cross_val_score will help us get the actual scoring 
from sklearn.model_selection import KFold, cross_val_score
#instantiate our random forest classifier 
#df = RandomForestClassifier(n_jobs=-1) # to enable run in parallel 
k_fold = KFold(n_splits=5) #the hypermeter is how many splits ie how many folds in our cross-validation 
cv_score = cross_val_score(log_reg, X_train, y_train, cv=k_fold, scoring='accuracy', n_jobs=-1)
cv_score


# In[73]:


# make the train/test split again so the training data is 0.8 of the full set...
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# now, compute scores for the 5 folds...
# remember, this makes 5 seperate models, and tests them each on a different 0.2 of the data set.
# the scores for these tests are returned in a list.
from sklearn.model_selection import cross_val_score

scores = cross_val_score(log_reg, X_train, y_train, cv=5, scoring='accuracy')
print(scores)
print(scores.mean())


# In[74]:


# import cross validation function
from sklearn.model_selection import cross_val_score

# Now, compute scores for the 5 folds (this makes 5 seperate models, and tests them 
# each on a different 0.2 of the data set- returning a list of these scores).
cv_scores = cross_val_score(log_reg , X_train, y_train, cv=5)

# print the mean of the list of scores
print("cv_scores mean: {}".format(np.mean(cv_scores)))


# In[75]:


from sklearn.metrics import confusion_matrix
y_pred = log_reg.predict(X_validation)
confusion_matrix(y_validation, y_pred)


# In[76]:


print("Test Accuracy =",log_reg.score(X_validation, y_validation))
cv_accuracy = np.mean(cross_val_score(log_reg, X_train, y_train, cv=5))
cv_accuracy


# In[77]:


# calculate accuracy of the predictions
from sklearn import metrics
print(metrics.accuracy_score(y_validation, y_pred))


# In[78]:


print(classification_report(y_validation, y_pred))


# In[ ]:





# In[79]:


lg = metrics.confusion_matrix(y_validation, log_reg.predict(X_validation))

plt.figure(figsize=(7,7))
sns.heatmap(lg, annot=True,
            fmt=".0f",
            linewidths=.5,
            square = True,
            cmap = 'Greens');
plt.ylabel('Actual label', fontsize = 15);
plt.xlabel('Predicted label', fontsize = 15);
plt.title('Accuracy Score: {}'.format(scores), size = 15);
plt.tick_params(labelsize= 15)


# In[80]:


metrics.plot_roc_curve(log_reg, X_validation, y_validation)
plt.show()


# In[81]:


from sklearn.tree import DecisionTreeClassifier
#print(dir(DecisionTreeClassifier))


# In[82]:


#cp_alpha,class_weight, criterion, max_depth, max_features, max_leaf_nodes, min_impurity_decrease, 
#min_impurity_split, min_samples_leaf,
#min_samples_split min_weight_fraction_leaf,random_state,splitter
#min_samples_leaf: 12
#min_samples_split: 2


# In[83]:


# import decision tree from sklearn
from sklearn import tree

# create and train the model
tree_clf = tree.DecisionTreeClassifier(criterion='gini',
                                       max_leaf_nodes = 44,
                                       min_samples_leaf = 12,
                                       min_samples_split = 2,
                                       max_depth = 6,
                                       random_state = 0,
                                       splitter = 'best')
tree_clf.fit(X_train, y_train)


# In[84]:


#Run random forest through cross-validation
#k-fold will facilate the spilting of the full data set into subsets 
#cross_val_score will help us get the actual scoring 
from sklearn.model_selection import KFold, cross_val_score
#instantiate our random forest classifier 
#df = RandomForestClassifier(n_jobs=-1) # to enable run in parallel 
k_fold = KFold(n_splits=5) #the hypermeter is how many splits ie how many folds in our cross-validation 
cv_score = cross_val_score(tree_clf, X_train, y_train, cv=k_fold, scoring='accuracy', n_jobs=-1)
cv_score


# In[85]:


from sklearn.metrics import confusion_matrix
y_pre= tree_clf.predict(X_validation)
confusion_matrix(y_validation, y_pre)


# In[86]:


score = cross_val_score(tree_clf, X_train, y_train, cv=5, scoring='accuracy')
print(score)
print(score.mean())


# In[87]:


print("Test Accuracy =",tree_clf.score(X_validation, y_validation))


# In[88]:


#print("Test Accuracy =",tree_clf.score(X_validation, y_validation))
cv_accuracy = np.mean(cross_val_score(tree_clf, X_train, y_train, cv=5))
cv_accuracy


# In[89]:


print(classification_report(y_validation, y_pre))


# In[90]:


tr = metrics.confusion_matrix(y_validation, tree_clf.predict(X_validation))

plt.figure(figsize=(7,7))
sns.heatmap(tr, annot=True,
            fmt=".0f",
            linewidths=.5,
            square = True,
            cmap = 'Greens');
plt.ylabel('Actual label', fontsize = 15);
plt.xlabel('Predicted label', fontsize = 15);
plt.title('Accuracy Score: {}'.format(score), size = 15);
plt.tick_params(labelsize= 15)


# In[91]:


metrics.plot_roc_curve(tree_clf, X_validation, y_validation)
plt.show()


# In[92]:


# encode variables
df_test = pd.get_dummies(df_clean, prefix_sep='_', drop_first=True)


# In[93]:


target='new_contract_this_campaign_yes'
feature=df_test.columns[df_clean.columns != targetName]
x_test = df_test[feature]
Y_test= df_test[target]


# In[94]:


x_test = scaler.transform(x_test)


# In[95]:


y_pred_neural = neural.predict(x_test)


# In[96]:


#metri = metrics.binary (Y_test, y_pred_neural)
A =  metrics.accuracy_score(Y_test,  y_pred_neural)
print("A:", metrics.accuracy_score(Y_test,  y_pred_neural))
print("AUC:", metrics.roc_auc_score(Y_test,  y_pred_neural))
print(classification_report(Y_test, y_pred_neural))


import matplotlib.pyplot as plt
from sklearn import datasets, metrics, model_selection, svm
metrics.plot_roc_curve(neural, x_test, Y_test) 
plt.show()


# In[105]:


predDifferences = abs(np.subtract(y_pred_neural, Y_test).ravel())
print("Fraction < 0.5:", len(np.where(predDifferences < 0.5)[0]) / len(Y_test))
print("Fraction > 0.5:", len(np.where(predDifferences > 0.5)[0]) / len(Y_test))


# In[98]:


from sklearn import linear_model
import matplotlib.pyplot as plt
import scikitplot as skplt
import pandas as pd


# In[ ]:


# get what the predicted probabilities are to use creating cumulative gains chart
predictions = logreg.predict_proba(X)

skplt.metrics.plot_cumulative_gain(
    y, X, figsize=(12, 8), title_fontsize=20, text_fontsize=18
)
plt.show()


# In[ ]:


pred_prob1 = neural.predict_proba(x_test)


# In[ ]:


from sklearn.metrics import roc_curve

# roc curve for models
fpr1, tpr1, thresh1 = roc_curve(Y_test, pred_prob1[:,1], pos_label=1)


# roc curve for tpr = fpr 
random_probs = [0 for i in range(len(Y_test))]
p_fpr, p_tpr, _ = roc_curve(Y_test, random_probs, pos_label=1)


# In[ ]:


from sklearn.metrics import roc_auc_score

# auc scores
auc_score1 = roc_auc_score(Y_test, pred_prob1[:,1])

print(auc_score1)


# In[ ]:


# matplotlib
import matplotlib.pyplot as plt
plt.style.use('seaborn')

# plot roc curves
plt.plot(fpr1, tpr1, linestyle='--',color='orange', label='Neural Network')
plt.plot(p_fpr, p_tpr, linestyle='--', color='blue')
# title
plt.title('ROC curve')
# x label
plt.xlabel('False Positive Rate')
# y label
plt.ylabel('True Positive rate')

plt.legend(loc='best')
plt.savefig('ROC',dpi=300)
plt.show();


# In[88]:


# Defines a DecisionTreeClassifier object
dt = DecisionTreeClassifier(
    random_state=1) 

# Possible values for max_leaf_nodes to try
param = range(6,45,2)

# Sets up GridSearchCV object and stores it in grid variable
grid = GridSearchCV(
    dt,
    {'max_leaf_nodes': param, 
     'criterion': ['entropy','gini']})

# Fits the grid to the training data 
grid.fit(X_train,y_train)

# Stores the optimum model in best_dt
best_dt = grid.best_estimator_

# Displays the optimum model
best_dt.get_params()


# In[72]:


# make some predictions on unseen data
y_pred = tree_clf.predict(X_validation)

# calculate accuracy of the predictions
from sklearn import metrics
print(metrics.accuracy_score(y_validation, y_pred))


# In[451]:


from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
# remember to change this path if you've saved the data somewhere else
#df=pd.read_csv("iris.csv")

# set features and targets
#targetName="new_contract_this_campaign_yes"
#df_clean.columns.get_loc(targetName)
#featureNames=df_clean.columns[np.where(df_clean.columns != targetName)]
#x = df_clean[featureNames]
#Y = df_clean[targetName]


dt = DecisionTreeClassifier(random_state=0)

#test train split
X_train, X_validation, y_train, y_validation = train_test_split(X, y, test_size = 0.33, random_state = 0 )

#standard scaler (fit transform on train, fit only on test)
sc = StandardScaler()
X_train = sc.fit_transform(X_train.astype(np.float))
X_validation= sc.transform(X_validation.astype(np.float))


#fit model
dt = dt.fit(X_train,y_train.values.ravel())
y_train_pred = dt.predict(X_train)
y_validation_pred = dt.predict(X_validation)

#print score
print('dt train score %.3f, dt test score: %.3f' % (
dt.score(X_train,y_train),
dt.score(X_validation, y_validation)))


# In[452]:


#Function to print best hyperparamaters: 
def print_best_params(gd_model):
    param_dict = gd_model.best_estimator_.get_params()
    model_str = str(gd_model.estimator).split('(')[0]
    print("\n*** {} Best Parameters ***".format(model_str))
    for k in param_dict:
        print("{}: {}".format(k, param_dict[k]))
    print()


# In[453]:


from sklearn.model_selection import train_test_split, GridSearchCV


###Challenge 2:Decision Tree parameter grid###
param_grid = dict(min_samples_leaf = np.arange(9,13,1,int),  #minimum number of samples required to be at the leaf node
                  max_depth = np.arange(4,7,1,int),           #maximum depth of the tree
                  min_impurity_decrease = [0,1,2],
                 )

#dt = GridSearchCV(DecisionTreeClassifier(random_state = 0, param_grid, cv=5, verbose=3, n_jobs=-1))
dt = GridSearchCV(dt, param_grid, cv=5, n_jobs=-1).fit(X_train, y_train)


#fit model
#dt = dt.fit(X_train,y_train.values())


#print score
print('\n\ndt train score %.3f, dt test score: %.3f' % (
dt.score(X_train,y_train),
dt.score(X_validation, y_validation)))
print_best_params(dt)


# In[598]:


import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
# remember to change this path if you've saved the data somewhere else
#df=pd.read_csv("iris.csv")

# set features and targets
#targetName="new_contract_this_campaign_yes"
#df_clean.columns.get_loc(targetName)
#featureNames=df_clean.columns[np.where(df_clean.columns != targetName)]
#x = df_clean[featureNames]
#Y = df_clean[targetName]


dt = DecisionTreeClassifier(random_state=0)

#test train split
X_train, X_validation, y_train, y_validation = train_test_split(X, y, test_size = 0.33, random_state = 0 )

#standard scaler (fit transform on train, fit only on test)
sc = StandardScaler()
X_train = sc.fit_transform(X_train.astype(np.float))
X_validation= sc.transform(X_validation.astype(np.float))


#fit model
dt = dt.fit(X_train,y_train.values.ravel())
y_train_pred = dt.predict(X_train)
y_validation_pred = dt.predict(X_validation)

#print score
print('dt train score %.3f, dt test score: %.3f' % (
dt.score(X_train,y_train),
dt.score(X_validation, y_validation)))


# In[599]:


#Function to print best hyperparamaters: 
def print_best_params(gd_model):
    param_dict = gd_model.best_estimator_.get_params()
    model_str = str(gd_model.estimator).split('(')[0]
    print("\n*** {} Best Parameters ***".format(model_str))
    for k in param_dict:
        print("{}: {}".format(k, param_dict[k]))
    print()


# In[600]:


from sklearn.model_selection import train_test_split, GridSearchCV


###Challenge 2:Decision Tree parameter grid###
param_grid = dict(min_samples_leaf = np.arange(9,13,1,int),  #minimum number of samples required to be at the leaf node
                  max_depth = np.arange(4,7,1,int),           #maximum depth of the tree
                  min_impurity_decrease = [0,1,2],
                 )

#dt = GridSearchCV(DecisionTreeClassifier(random_state = 0, param_grid, cv=5, verbose=3))
dt = GridSearchCV(dt, param_grid, cv=5, n_jobs=-1).fit(X_train, y_train)


#fit model
#dt = dt.fit(X_train,y_train.values.ravel())


#print score
print('\n\ndt train score %.3f, dt test score: %.3f' % (
dt.score(X_train,y_train),
dt.score(X_validation, y_validation)))
print_best_params(dt)


# In[ ]:


#Evaluation.


# In[169]:


# encode variables
df_test = pd.get_dummies(df_clean, prefix_sep='_', drop_first=True)


# In[170]:


target='new_contract_this_campaign_yes'
feature=df_test.columns[df_clean.columns != targetName]
x_test = df_test[feature]
Y_test= df_test[target]


# In[171]:


x_test = scaler.transform(x_test)


# In[172]:


y_pred_neural = neural.predict(x_test)


# In[173]:


#metri = metrics.binary (Y_test, y_pred_neural)
A =  metrics.accuracy_score(Y_test,  y_pred_neural)
print("A:", metrics.accuracy_score(Y_test,  y_pred_neural))
print("AUC:", metrics.roc_auc_score(Y_test,  y_pred_neural))
print(classification_report(Y_test, y_pred_neural))


import matplotlib.pyplot as plt
from sklearn import datasets, metrics, model_selection, svm
metrics.plot_roc_curve(neural, x_test, Y_test) 
plt.show()


# In[ ]:





# In[174]:


cn = metrics.confusion_matrix(Y_test, neural.predict(x_test))

plt.figure(figsize=(5,5))
sns.heatmap(cn, annot=True,
            fmt=".0f",
            linewidths=.5,
            square = True,
            cmap = 'Blues');
plt.ylabel('Actual label', fontsize = 10);
plt.xlabel('Predicted label', fontsize = 10);
#plt.title('Accuracy Score: {}'.format(score), size = 10);
plt.tick_params(labelsize= 10)


# In[200]:


# how close are the predictions?
from sklearn import metrics
print("A:", metrics.accuracy_score(Y_test,  y_pred_neural))
print("AUC:", metrics.roc_auc_score(Y_test,  y_pred_neural))


# how many under 1 min, 3 mins?
#predDifferences = abs(y_pred - y_test)
#np.where(predDifferences < 3)
Differences = abs(np.subtract(y_pred_neural, Y_test).ravel())
print("Fraction < 1min:", len(np.where(Differences < 0.5)[0]) / len(Y_test))
print("Fraction < 3min:", len(np.where(Differences > 0.5)[0]) / len(Y_test))

# distributions
hist, bins = np.histogram(Differences, bins=range(0,15,1))
width = 0.7 * (bins[1] - bins[0])
center = (bins[:-1] + bins[1:]) / 2
pyplot.scatter(center, hist)


# In[196]:


from numpy import where
from collections import Counter
from sklearn.datasets import make_blobs
from matplotlib import pyplot

# summarize first few examples
for i in range(10):
	print(X[i], y[i])
# plot the dataset and color the by class label
for label, _ in counter.items():
	row_ix = where(y == label)[0]
	pyplot.scatter(X[row_ix, 0], X[row_ix, 1], label=str(label))
pyplot.legend()
pyplot.show()


# In[90]:


pred_prob1 = neural.predict_proba(X_validation)
pred_prob2 = log_reg.predict_proba(X_validation)
pred_prob3 = tree_clf.predict_proba(X_validation)


# In[91]:


from sklearn.metrics import roc_curve

# roc curve for models
fpr1, tpr1, thresh1 = roc_curve(y_validation, pred_prob1[:,1], pos_label=1)
fpr2, tpr2, thresh2 = roc_curve(y_validation, pred_prob2[:,1], pos_label=1)
fpr3, tpr3, thresh3 = roc_curve(y_validation, pred_prob3[:,1], pos_label=1)

# roc curve for tpr = fpr 
random_probs = [0 for i in range(len(y_validation))]
p_fpr, p_tpr, _ = roc_curve(y_validation, random_probs, pos_label=1)


# In[93]:


from sklearn.metrics import roc_auc_score

# auc scores
auc_score1 = roc_auc_score(y_validation, pred_prob1[:,1])
auc_score2 = roc_auc_score(y_validation, pred_prob2[:,1])
auc_score3 = roc_auc_score(y_validation, pred_prob3[:,1])

print(auc_score1, auc_score2, auc_score3)


# In[94]:


# matplotlib
import matplotlib.pyplot as plt
plt.style.use('seaborn')

# plot roc curves
plt.plot(fpr1, tpr1, linestyle='--',color='orange', label='Neural Network')
plt.plot(fpr2, tpr2, linestyle='--',color='green', label='Logistic Regression')
plt.plot(fpr3, tpr3, linestyle='--',color='red', label='Decision Tree')
plt.plot(p_fpr, p_tpr, linestyle='--', color='blue')
# title
plt.title('ROC curve')
# x label
plt.xlabel('False Positive Rate')
# y label
plt.ylabel('True Positive rate')

plt.legend(loc='best')
plt.savefig('ROC',dpi=300)
plt.show();


# In[584]:


import random

def mutationOperator(features):
    feat_to_flip = random.choice(range(0,len(features))) 
    
    if(features[feat_to_flip] ==True):
        features[feat_to_flip] = False
    else:
        features[feat_to_flip] = True
    
    return features


# In[601]:


def objective(x_train, y_train, model, features_to_include):
    # Determine the splits
    splits = KFold(n_splits=10)
    # Test Model
    score = np.mean(cross_val_score(model, X_train[:, features_to_include], y_train, cv=splits, scoring='accuracy'))
    return score


# In[804]:


def localSearchFeatureSelection(x_train, y_train, model, current_x, number_of_iterations):
    current_fitness = objective(x_train, y_train, model, current_x)

    for i in range(0,number_of_iterations):
        # mutate the current solution
        new_x = mutationOperator(current_x.copy())
        # evaluate it
        new_fitness = objective(x_train, y_train, model, new_x)
        
        if(new_fitness > current_fitness):
            current_x = new_x
            current_fitness = new_fitness

        print("Iteration",i, ": Selected Features:", str(sum(current_x)),"/",str(x_train.shape[1]),"Fitness:", current_fitness)
    return current_x


# In[805]:


# We'll use a decision tree
model = DecisionTreeClassifier()
# every feature is set to True in that it should be included
all_features = [True] * (X_train.shape[1])
# We can test the full feature subset like this
print("The cross validation accuracy on the full training data is", objective(X_train, y_train, model, all_features))


# In[604]:


from sklearn.feature_selection import RFE

model = DecisionTreeClassifier()
#Initializing RFE model
rfe = RFE(model, 7)
#Transforming data using RFE
X_rfe = rfe.fit_transform(X,y)  
#Fitting the data to model
model.fit(X_rfe,y)
print(rfe.support_)
print(rfe.ranking_)


# In[605]:


#no of features
nof_list=np.arange(1,13)            
high_score=0
#Variable to store the optimum features
nof=0           
score_list =[]
for n in range(len(nof_list)):
    X_train, X_validation, y_train, y_validation = train_test_split(X,y, test_size = 0.3, random_state = 0)
    model = DecisionTreeClassifier()
    rfe = RFE(model,nof_list[n])
    X_train_rfe = rfe.fit_transform(X_train,y_train)
    X_test_rfe = rfe.transform(X_validation)
    model.fit(X_train_rfe,y_train)
    score = model.score(X_test_rfe,y_validation)
    score_list.append(score)
    if(score>high_score):
        high_score = score
        nof = nof_list[n]
print("Optimum number of features: %d" %nof)
print("Score with %d features: %f" % (nof, high_score))


# In[944]:


warnings.filterwarnings('ignore')
plt.figure(figsize=(16,5))
plt.subplot(1,2,1)
sns.distplot(df_train['age'])


# In[ ]:


selected = ['age', 'current_balance', 'this_campaign',
       'last_contact_this_campaign_day', 'job_blue-collar', 'job_entrepreneur',
       'job_housemaid', 'job_management', 'job_retired', 'job_self-employed',
       'job_services', 'job_student', 'job_technician', 'job_unemployed',
       'job_unknown', 'housing_yes', 'education_secondary',
       'education_tertiary', 'has_tv_package_yes', 'married_married',
       'married_single', 'arrears_yes', 'last_contact_telephone',
       'last_contact_unknown', 'last_contact_this_campaign_month_aug',
       'last_contact_this_campaign_month_dec',
       'last_contact_this_campaign_month_feb',
       'last_contact_this_campaign_month_jan',
       'last_contact_this_campaign_month_jul',
       'last_contact_this_campaign_month_jun',
       'last_contact_this_campaign_month_mar',
       'last_contact_this_campaign_month_may',
       'last_contact_this_campaign_month_nov',
       'last_contact_this_campaign_month_oct',
       'last_contact_this_campaign_month_sep',
       'outcome_previous_campaign_other', 'outcome_previous_campaign_success',
       'outcome_previous_campaign_unknown']
model.fit(X_train[selected], y_train)


# In[ ]:


from sklearn.model_selection import GridSearchCV
# Define the Param Grid
param_grid = {"hidden_layer_sizes": [(5), (10)],
              "activation": ['identity', 'tanh', 'relu', 'logistic'],
              "solver": ['adam', 'sgd'],
              "alpha": [0.01, 0.001]}


# Determine the splits and perform the grid search
grid = GridSearchCV(neural, param_grid, cv=5, n_jobs=-1).fit(X_train, y_train)

# Select the best estimators
neural_tuned=grid.best_estimator_

# Output the results
print("Best Hyperparameters found: " + str(grid.best_params_))
print("Cross Validation accuracy: " + str(neural_tuned.score(X_train,y_train)))


# In[ ]:


from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
import numpy as np



# Create a model and set the splits for k fold cross validation
tree_model = DecisionTreeClassifier()
splits = KFold(n_splits=10)


# In[ ]:


cv_score = np.mean(cross_val_score(tree_model, X_train, y_train, cv=splits, scoring='accuracy'))
print("Cross Validation Score with all features: ", str(cv_score))

tree_model.fit(X_train, y_train)
y_pred = tree_model.predict(X_validation)
print("Test data score with all features: ", str(sum(y_pred == y_validation)/len(y_validation)))

