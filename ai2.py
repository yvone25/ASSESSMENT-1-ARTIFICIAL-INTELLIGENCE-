import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt

df = pd.read_csv('/Users/yvonenicole/Desktop/youtube-top-100-songs-2025.csv')

def popularity_check(row):
    score = 0
    
    view_col = None
    for col in df.columns:
        if 'view' in col.lower() or 'count' in col.lower():
            if df[col].dtype in ['int64', 'float64']:
                view_col = col
                break
    if view_col is None:
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
        view_col = numeric_cols[0] if len(numeric_cols) > 0 else df.columns[0]
    
    if row[view_col] >= 1000000000:
        score += 3
    elif row[view_col] >= 500000000:
        score += 2
    elif row[view_col] >= 100000000:
        score += 1

    like_col = None
    for col in df.columns:
        if 'like' in col.lower():
            if df[col].dtype in ['int64', 'float64']:
                like_col = col
                break
    
    if like_col and row[view_col] > 0:
        engagement_ratio = row[like_col] / row[view_col]
        if engagement_ratio >= 0.1:
            score += 2
        elif engagement_ratio >= 0.05:
            score += 1

    duration_col = None
    for col in df.columns:
        if 'duration' in col.lower() or 'length' in col.lower():
            if df[col].dtype in ['int64', 'float64']:
                duration_col = col
                break
    
    if duration_col:
        if 120 <= row[duration_col] <= 240:
            score += 2
        elif 90 <= row[duration_col] <= 300:
            score += 1

    if score >= 6:
        return "Viral Hit"
    elif score >= 4:
        return "Very Popular"
    elif score >= 2:
        return "Popular"
    else:
        return "Moderate"

df["PopularityLevel"] = df.apply(popularity_check, axis=1)

popularity_counts = df["PopularityLevel"].value_counts()
popularity_counts.plot.bar(x="Popularity Level", y="Number of Songs")
plt.title("Song Popularity Levels by View Count and Engagement")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

def class_popular(level):
    if level in ["Viral Hit", "Very Popular"]:
        return 1
    else:
        return 0

view_col = None
for col in df.columns:
    if 'view' in col.lower() or 'count' in col.lower():
        if df[col].dtype in ['int64', 'float64']:
            view_col = col
            break
if view_col is None:
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    view_col = numeric_cols[0] if len(numeric_cols) > 0 else df.columns[0]

threshold = df[view_col].quantile(0.75)
df["Actual_Popular"] = (df[view_col] >= threshold).astype(int)

df["Predicted_Popular"] = df["PopularityLevel"].apply(class_popular)

y_true = df["Actual_Popular"]
y_pred = df["Predicted_Popular"]

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1 Score:  {f1:.3f}")

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
values = [accuracy, precision, recall, f1]

plt.figure(figsize=(7, 5))
bars = plt.bar(metrics, values)

for bar in bars:
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{bar.get_height():.2f}", ha='center', fontsize=10, fontweight='bold')

plt.ylim(0, 1)  
plt.title("Song Popularity Prediction Model Evaluation Metrics", fontsize=14, fontweight='bold')
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

print("\n🏆 TOP 10 SONGS BY POPULARITY SCORE:")
top_songs = df.nlargest(10, view_col)
name_col = None
for col in df.columns:
    if any(keyword in col.lower() for keyword in ['title', 'song', 'name', 'track']):
        if df[col].dtype == 'object':
            name_col = col
            break
if name_col is None:
    name_col = df.columns[0]

for i, (idx, song) in enumerate(top_songs.iterrows(), 1):
    song_name = str(song[name_col])
    views = song[view_col]
    popularity = song["PopularityLevel"]
    print(f"{i}. {song_name} - {views:,.0f} views ({popularity})")
```