import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("output/tracks.csv")
print(df.head())
print(len(df), "rows,", df.track_id.nunique(), "tracks")
# Longest tracks
print(df.groupby("track_id").size().sort_values(ascending=False).head())

longest = df.groupby("track_id").size().idxmax()
path = df[df.track_id == longest]
plt.plot(path.cx, path.cy)
# Image y goes down so flip it so it looks like the video
plt.gca().invert_yaxis()
plt.title(f"track {longest}")
plt.show()