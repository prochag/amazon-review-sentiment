import pandas as pd

reviews = pd.DataFrame({
    "review": ["Great product!", "Terrible, broke in a day", "It's okay"],
    "star_rating": [5, 1, 3],
})
print(reviews)
print("Average rating:", reviews["star_rating"].mean())
