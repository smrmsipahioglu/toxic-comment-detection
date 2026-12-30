# -*- coding: utf-8 -*-
"""Toxic comment detection with LSTM."""


import pandas as pd
import numpy as np
from collections import Counter
import string
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Flatten, Dropout
from tensorflow.keras import regularizers
import seaborn as sns
import tensorflow as tf
from IPython.display import display

# This function loads data from a CSV file, removes the 'id' column, and returns the modified DataFrame.
def load_data(file_path):
    main_data = pd.read_csv(file_path)
    data = main_data.copy()
    data.drop(columns=['id'], inplace=True)
    return data
#This function displays the class proportions and a bar chart for each specified column in the dataset.
def display_class_proportions(data, columns_list):
    for col in columns_list:
        display(data[col].value_counts().to_frame())
        ratio = (data[col].value_counts()[0] / data[col].value_counts()[1]).round(2)
        print(f"0s : 1s  ::  {ratio} : 1")
        plt.bar([0, 1], data[col].value_counts())
        plt.title(f"Class Proportions for {col}")
        plt.show()

#This function preprocesses the data by: Duplicating rows with toxic comments.
#Lowercasing and removing punctuation from the 'comment_text' column.
#Analyzing the distribution of word counts in comments.
#Creating a histogram of word counts.
#Extracting toxic words and their counts, then saving them to a CSV file.
#Adding a new column ('Num_words_text') representing the number of words in each comment.
def preprocess_data(data):
    data1 = data[data['toxic'] == 1]
    data0 = data[data['toxic'] == 0]
    data = pd.concat([data, data1, data1], axis=0)

    data['comment_text'] = data['comment_text'].str.lower().str.translate(str.maketrans("", "", string.punctuation))
    data['comment_text'] = data['comment_text'].replace(r'http\S+', 'URL', regex=True)
    data['comment_text'] = data['comment_text'].replace(r'\d+', '', regex=True)


    data['words'] = data['comment_text'].str.split()
    data['word_count'] = data['words'].str.len()

    plt.hist(data['word_count'], bins=50)
    plt.title("Distribution of Word Numbers in the Data Set")
    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")
    plt.show()

    toxic_words_list = data[data['toxic'] == 1]['words'].explode().tolist()
    toxic_word_counter = Counter(toxic_words_list)
    toxic_word_counts = toxic_word_counter.items()

    df_toxic_words = pd.DataFrame(toxic_word_counts, columns=['Word', 'Count'])
    df_toxic_words.to_csv('toxic_word_counts.csv', index=False)

    data['Num_words_text'] = data['comment_text'].apply(lambda x: len(str(x).split()))

    return data
#This function takes in the preprocessed data and performs the following:

#Splits the entire dataset into training and testing sets using train_test_split. The testing set size is set to 20% of the total data.
#Resets the index of both training and testing sets for convenience.
#Further splits the training set into training and validation sets using train_test_split. The validation set size is set to 20% of the training set. The stratify parameter is used to ensure that the class distribution in the training and validation sets remains similar.
#Returns the X_train, X_valid, y_train, y_valid, and test_data.

def split_data(data):
    train_data, test_data = train_test_split(data, test_size=0.2)
    train_data.reset_index(drop=True, inplace=True)
    test_data.reset_index(drop=True, inplace=True)

    X_train, X_valid, y_train, y_valid = train_test_split(
        train_data['comment_text'].tolist(),
        train_data['toxic'].tolist(),
        test_size=0.2,
        stratify=train_data['toxic'].tolist(),
        random_state=0
    )

    return X_train, X_valid, y_train, y_valid, test_data

#Here, the code loads the data from a CSV file, displays the class proportions for specified columns
#using the display_class_proportions function, preprocesses the data using the preprocess_data function,
#and then splits the data into training, validation, and testing sets using the split_data function.

file_path = "trainDataset.csv"
columns_list = ['toxic','threat']

data = load_data(file_path)
display_class_proportions(data, columns_list)
data = preprocess_data(data)
X_train, X_valid, y_train, y_valid, test_data = split_data(data)

#This provides a quick overview of the distribution of toxic and non-toxic comments in the dataset.
print('===========Train Data =========')
print(data['toxic'].value_counts())
print(len(data))


print('===========Test Data =========')
print(test_data['toxic'].value_counts())
print(len(test_data))

#The Tokenizer class from Keras is used to tokenize the text data.
#num_words specifies the maximum number of words to keep, based on word frequency.
#Words that are not in the vocabulary will be replaced with the out-of-vocabulary token "unk".
num_words = 50000

tokenizer = Tokenizer(num_words=num_words,oov_token="unk")

#The tokenizer is fitted on the training data (X_train) to build the vocabulary.
tokenizer.fit_on_texts(X_train)

#The text sequences are generated using the fitted tokenizer for training, validation, and test sets.
x_train = tokenizer.texts_to_sequences(X_train)
x_valid = tokenizer.texts_to_sequences(X_valid)
x_test  = tokenizer.texts_to_sequences(test_data['comment_text'].tolist())

#The sequences are padded to ensure they all have the same length (maxlen=50 in this case).
#This step is crucial for creating consistent input shapes for neural networks.
x_train = pad_sequences(x_train, padding='post', maxlen=50)
x_valid = pad_sequences(x_valid, padding='post', maxlen=50)
x_test = pad_sequences(x_test, padding='post', maxlen=50)

#The labels are converted to numpy arrays for further processing.
train_labels = np.asarray(y_train)
valid_labels = np.asarray(y_valid)
test_labels = np.asarray(test_data['toxic'].tolist())

#TensorFlow datasets are created from the numpy arrays.
#This can be helpful for efficient handling of data during training and evaluation in TensorFlow models.
train_ds = tf.data.Dataset.from_tensor_slices((x_train,train_labels))
valid_ds = tf.data.Dataset.from_tensor_slices((x_valid,valid_labels))
test_ds = tf.data.Dataset.from_tensor_slices((x_test,test_labels))

num_words = 50000
tokenizer = Tokenizer(num_words=num_words, oov_token="unk")
tokenizer.fit_on_texts(X_train)

X_train = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=50, truncating="post")
X_valid = pad_sequences(tokenizer.texts_to_sequences(X_valid), padding='post', maxlen=50)

#These variables define the maximum number of words in the vocabulary (max_features) and the dimensionality of the embedding space (embedding_dim).
max_features = 50000
embedding_dim = 32
#This part adds an Embedding layer to the model.
#The Embedding layer is responsible for creating word embeddings.
#It takes as input an integer matrix, where each entry is a sequence of integers representing words.
#The embeddings_regularizer parameter adds regularization to the embedding weights.

model = Sequential()
model.add(Embedding(max_features + 1, embedding_dim, embeddings_regularizer=regularizers.l2(0.005)))
#A Dropout layer is added to prevent overfitting. It randomly drops a fraction of input units during training.
model.add(Dropout(0.4))

#The LSTM (Long Short-Term Memory) layer is added with dropout for regularization.
#The return_sequences=True parameter indicates that the layer should return the full sequence of outputs for each input sequence.
model.add(LSTM(embedding_dim, dropout=0.2, recurrent_dropout=0.2, return_sequences=True,
               kernel_regularizer=regularizers.l2(0.005),
               bias_regularizer=regularizers.l2(0.005)))
model.add(Flatten())
#The Flatten layer is added to flatten the output of the LSTM layer, preparing it for the dense layers.
model.add(Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.001),
                bias_regularizer=regularizers.l2(0.001)))
#A Dense layer with 512 units and ReLU activation is added. This layer uses L2 regularization for both the kernel (weights) and bias.
model.add(Dropout(0.4))
#Another Dropout layer is added for regularization.
model.add(Dense(1, activation='sigmoid'))  # Binary classification için çıkış katmanı
#The final Dense layer with a single unit and sigmoid activation is added for binary classification.
#This layer outputs a probability indicating the likelihood of a comment being toxic.
model.summary()
#This line prints a summary of the model architecture.

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
#The model is compiled with binary cross-entropy loss and the Adam optimizer. The accuracy metric is used for evaluation.
y_train = np.array(y_train)
y_valid = np.array(y_valid)
#The model is trained using the training data (X_train, y_train) for 15 epochs with a batch size of 64.
#The validation data (X_valid, y_valid) is used for validation during training. The training history is stored in the history variable.
history = model.fit(X_train, y_train, epochs=15, batch_size=32, validation_data=(X_valid, y_valid))

#A subset (10%) of the data is randomly sampled for testing.
#The comments in the test set are tokenized and padded using the same tokenizer and parameters used during training.
#The model makes predictions on the test set.
test_data = data.sample(frac=0.1, random_state=42)

X_test = pad_sequences(tokenizer.texts_to_sequences(test_data['comment_text']), padding='post', maxlen=50)
predictions = model.predict(X_test)

#Predictions are binarized using a threshold of 0.9.
#The classification report is printed, including precision, recall, and F1-score, among other metrics.

cutoff = 0.9
test_data['pred_toxic'] = np.where(predictions >= cutoff, 1, 0)


actual_labels = test_data['toxic'].values

print(classification_report(actual_labels, test_data['pred_toxic'].values))

#Two plots are created to visualize the training and validation loss and accuracy over epochs.
plt.figure(figsize=(12, 6))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()


from sklearn.metrics import roc_curve, auc

#The ROC curve and Area Under the Curve (AUC) are computed and visualized.
#The ROC curve shows the trade-off between sensitivity (true positive rate) and specificity (true negative rate).
test_data = data.sample(frac=0.1, random_state=42)

X_test = pad_sequences(tokenizer.texts_to_sequences(test_data['comment_text']), padding='post', maxlen=50)
predictions = model.predict(X_test)

cutoff = 0.9
test_data['pred_toxic'] = np.where(predictions >= cutoff, 1, 0)

actual_labels = test_data['toxic'].values

print(classification_report(actual_labels, test_data['pred_toxic'].values))

fpr, tpr, thresholds = roc_curve(actual_labels, predictions)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = {:.2f})'.format(roc_auc))
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()

import nltk
from nltk.corpus import stopwords
#This part imports the necessary libraries from the Natural Language Toolkit (NLTK) and downloads the list of English stopwords.
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

plt.figure(figsize=(12, 6))
toxic_data = data[data['toxic'] == 1]
toxic_words_list = toxic_data['words'].explode().tolist()
filtered_toxic_words = [word for word in toxic_words_list if word.lower() not in stop_words]

toxic_word_counter = Counter(filtered_toxic_words)
toxic_word_counts = toxic_word_counter.items()
#The code extracts words from comments labeled as toxic, filters out common stopwords, and then counts the frequency of each toxic word.

top_toxic_words = dict(sorted(toxic_word_counts, key=lambda x: x[1], reverse=True)[:50])
plt.bar(top_toxic_words.keys(), top_toxic_words.values(), color='red')
plt.title("Top 50 Most Frequent Toxic Words (Excluding Stop Words)")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.xticks(rotation=45, ha='right')
plt.show()
#The code selects the top 50 most frequent toxic words (excluding stopwords) and plots a bar chart to visualize their frequencies.
#The plot is customized with titles, labels, and rotation of x-axis labels for better readability.


import nltk
nltk.download('punkt_tab')

import nltk

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
import matplotlib.pyplot as plt

nltk.download('vader_lexicon')

#This part imports necessary libraries from NLTK, downloads the VADER lexicon, and imports Matplotlib for visualization.
sia = SentimentIntensityAnalyzer()
#The SentimentIntensityAnalyzer object is created for sentiment analysis.

def perform_sentiment_analysis(text):
    sentences = sent_tokenize(text)
    sentence_sentiments = [sia.polarity_scores(sentence) for sentence in sentences]
    overall_sentiment = sia.polarity_scores(text)
    if overall_sentiment['compound'] >= 0.05:
        overall_sentiment_label = "Positive"
    elif overall_sentiment['compound'] <= -0.05:
        overall_sentiment_label = "Negative"
    else:
        overall_sentiment_label = "Neutral"
    return sentence_sentiments, overall_sentiment, overall_sentiment_label
#This function performs sentiment analysis on a given text.
#It tokenizes the text into sentences, computes sentiment scores for each sentence, and assigns an overall sentiment label based on the compound score.
data['sentence_sentiments'], data['overall_sentiment'], data['overall_sentiment_label'] = zip(*data['comment_text'].apply(perform_sentiment_analysis))
sentiment_counts = data['overall_sentiment_label'].value_counts()
#The sentiment analysis function is applied to each comment in the dataset, and the results are stored in new columns.

plt.figure(figsize=(8, 5))
sentiment_counts.plot(kind='bar', color=['green', 'red', 'gray'])
plt.title('Number of Comments According to Sentiment')
plt.xlabel('Sentiment Status')
plt.ylabel('The number of Comment')
plt.show()
#The code creates a bar chart to visualize the distribution of sentiments in the dataset.
#Sentiments are categorized as positive (green), negative (red), or neutral (gray) based on the VADER compound scores.

def predict_toxicity(model, text, tokenizer, cutoff=0.9):
#Accepts parameters model, text, tokenizer, and cutoff.
#This fuction is used for the text in the text parameter to make toxicity predictions using the specified model and tokenizer.
#Prepares the text for the model using the pad_sequences function.
#It uses model.predict to make toxicity predictions for the text and assigns the result to the prediction variable.
#Labels the text as toxic or non-toxic based on a threshold value defined by cutoff (stored in the toxicity_label variable).
#If the prediction score is above 0.9 (another specified threshold), labels the comment as suspicious.
#It calculates the prediction score as a percentage and assigns it to the prediction_score variable.
#Finally, returns the values of toxicity_label and prediction_score.

    sequence = pad_sequences(tokenizer.texts_to_sequences([text]), padding='post', maxlen=50)
    prediction = model.predict(sequence)[0]
    toxicity_label = 1 if prediction >= cutoff else 0

    if prediction > 0.9:
        toxicity_label = 1

    prediction_score = round(prediction[0] * 100, 2)

    return toxicity_label, prediction_score

input_file_path = "testDataset.csv"
output_file_path = "pred_test.csv"

comments_df = pd.read_csv(input_file_path)

# Create new columns for predictions
comments_df['Toxicity_Label'], comments_df['Prediction_Score'] = zip(*comments_df['comment_text'].apply(
    lambda x: predict_toxicity(model, x, tokenizer)
))

# Save the DataFrame with predictions to a new CSV file
comments_df.to_csv(output_file_path, index=False)

example_text = "Just shut up and stay shut. Don't edit anymore"

# Using the prediction function, it makes toxicity predictions.
toxicity_label, prediction_score = predict_toxicity(model, example_text, tokenizer)

# It shows the predictions
print(f'The example text for prediction toxic or non-toxic:{example_text}')
print(f'Toxicity Label: {toxicity_label}\nPrediction Score: {prediction_score}')

import matplotlib.pyplot as plt

toxicity_counts = comments_df['Toxicity_Label'].value_counts()
plt.bar(toxicity_counts.index, toxicity_counts.values, color=['blue', 'purple'])

plt.xlabel('Toxicity Label')
plt.ylabel('Number of Comments')
plt.title('Distribution of Toxicity Labels in Comments')
plt.xticks([0, 1], ['Non-Toxic', 'Toxic'])
plt.show()
