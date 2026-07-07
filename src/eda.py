import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load train data
df = pd.read_csv('../data/train_data.csv')

# Print columns for debugging
print("Available columns in CSV:", list(df.columns))

# Basic stats
print(df.head())
print(df['label'].value_counts())  # Updated to 'label'

# Visualize sentiment distribution
sns.countplot(x='label', data=df)  
plt.title('Sentiment Distribution')
plt.xticks(rotation=45)
plt.show()

# Text length analysis
df['text_length'] = df['text'].apply(len)
sns.histplot(df['text_length'], bins=50)
plt.title('Text Length Distribution')
plt.show()

# Optional: Encode labels for future use (e.g., in training)
label_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
df['label_encoded'] = df['label'].map(label_mapping)
print("Encoded label distribution:", df['label_encoded'].value_counts())

print("EDA complete.")