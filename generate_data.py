"""
Generate movie database and similarity matrix pickle files
Based on movie genres and features - with REAL POSTER IMAGES embedded as base64
"""

import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import base64
import io
from PIL import Image

# TMDB Poster URLs for all 51 movies (verified working links)
POSTER_URLS = {
    "Avatar": "https://image.tmdb.org/t/p/w500/jRXYjXNq0Cs2TcJjLkki24MLp7u.jpg",
    "Avatar: The Way of Water": "https://image.tmdb.org/t/p/w500/t6HIqrRAclMCA60NsSmeqe9RmNV.jpg",
    "The Dark Knight": "https://image.tmdb.org/t/p/w500/qJ2tW6WMUDux911r6m7haI2nRBA.jpg",
    "Inception": "https://image.tmdb.org/t/p/w500/oYuLEt3zVCKq57qu2F8dT7NIa6f.jpg",
    "The Matrix": "https://image.tmdb.org/t/p/w500/f89U3ADr1ohrO4fBAPqVyW447m8.jpg",
    "Titanic": "https://image.tmdb.org/t/p/w500/9xjZS2rlVxm8SFx8kPC3aIGCOYQ.jpg",
    "Interstellar": "https://image.tmdb.org/t/p/w500/gEU2QniE6E77NI6lCu244myL7ga.jpg",
    "The Shawshank Redemption": "https://image.tmdb.org/t/p/w500/q6y0Go1tsGEsmtFryDOJo3dEmqu.jpg",
    "Pulp Fiction": "https://image.tmdb.org/t/p/w500/d5iIlFn5s0ImszYzBPb8JPIfbXD.jpg",
    "Forrest Gump": "https://image.tmdb.org/t/p/w500/arw2vcBveWOVZr6pxd9XTd1TdQa.jpg",
    "The Godfather": "https://image.tmdb.org/t/p/w500/3bhkrj58Vtu7enYsRolD1fZvM15.jpg",
    "Fight Club": "https://image.tmdb.org/t/p/w500/pB8BM7pdSp6B6Ih7QZ4DrQ3PmJK.jpg",
    "The Lion King": "https://image.tmdb.org/t/p/w500/sKCr78MXSLixwmZ3WXwGrWH6oPG.jpg",
    "Jurassic Park": "https://image.tmdb.org/t/p/w500/oU7Oq2kFAAlGqbU4VoAE36g4hoI.jpg",
    "The Avengers": "https://image.tmdb.org/t/p/w500/RYMX2mLQFnWJoXW8ONYX7eMY8lg.jpg",
    "Iron Man": "https://image.tmdb.org/t/p/w500/78lPtwv72eTNqFW9COBYI0dWDJa.jpg",
    "Spider-Man": "https://image.tmdb.org/t/p/w500/wSTvJGz7QbiqmQSB3WWHQ07ZKXL.jpg",
    "Captain America: The Winter Soldier": "https://image.tmdb.org/t/p/w500/5TQ6JnMkp9yybKQHX9Sa4SmHRzZ.jpg",
    "Thor": "https://image.tmdb.org/t/p/w500/prSZX8e5zDB2dXvxy3ScVPlMt0O.jpg",
    "Black Panther": "https://image.tmdb.org/t/p/w500/uxzzxijgPIY7slzFvMotPv8wjKA.jpg",
    "Guardians of the Galaxy": "https://image.tmdb.org/t/p/w500/r7vmzFcTJTANrWMKJ7ssnVIFz0d.jpg",
    "Doctor Strange": "https://image.tmdb.org/t/p/w500/uGBVl3zc3jHMo7MtHdg5qqCCToI.jpg",
    "Ant-Man": "https://image.tmdb.org/t/p/w500/pZOIXkjRfawBuYt3xVXr5F5CJHL.jpg",
    "Wonder Woman": "https://image.tmdb.org/t/p/w500/gx1673MFgAKDguCmKMM0lGX8y7w.jpg",
    "Aquaman": "https://image.tmdb.org/t/p/w500/5Kg76ldv7VxeX9YlcQXiowHgdX6.jpg",
    "The Flash": "https://image.tmdb.org/t/p/w500/rktDFPbfHfUbArZ6OOOats2Hjxs.jpg",
    "Deadpool": "https://image.tmdb.org/t/p/w500/inVq3FRqcYIRl2la8iZJkCItNnI.jpg",
    "Venom": "https://image.tmdb.org/t/p/w500/2uNW4WbgBXL25BPk9kYO6mXymQD.jpg",
    "Morbius": "https://image.tmdb.org/t/p/w500/jn72aSCW47G7f2OosUGTJFl2TCC.jpg",
    "The Dark Knight Rises": "https://image.tmdb.org/t/p/w500/hr0L2aueqlP2BYUblTTjmtn41Gr.jpg",
    "Batman Begins": "https://image.tmdb.org/t/p/w500/8RW2runSEc34IwKN2D1aPcJd2UL.jpg",
    "Man of Steel": "https://image.tmdb.org/t/p/w500/tsRy63Mu5cu3rYi6FsDxvvLzXpe.jpg",
    "Batman v Superman": "https://image.tmdb.org/t/p/w500/5UsK3grJvtQrtzEgqNlDljJW96w.jpg",
    "Justice League": "https://image.tmdb.org/t/p/w500/eifGNCSDuxJeS1loAXil5bIGgvC.jpg",
    "Zack Snyder's Justice League": "https://image.tmdb.org/t/p/w500/uxKfDYbVxwCR0Iln0vWkUW9x8Ow.jpg",
    "The Suicide Squad": "https://image.tmdb.org/t/p/w500/kb4s0ML0iVZlG6wAKbbs9NAm6Xm.jpg",
    "Shazam": "https://image.tmdb.org/t/p/w500/xneopMZc2wXCFv0MCVcn8AFuqLH.jpg",
    "Black Adam": "https://image.tmdb.org/t/p/w500/3zXceNTtyj5FLjwQXuPvLYK5YYL.jpg",
    "Joker": "https://image.tmdb.org/t/p/w500/udDclJoHjfjb8M8y1IAgKSYeBUh.jpg",
    "The Batman": "https://image.tmdb.org/t/p/w500/74xTEgt7R36Fpooo50r9T25onhq.jpg",
    "Eternals": "https://image.tmdb.org/t/p/w500/bcCBq9N1EMo3dbtUk3RsaNBFWS8.jpg",
    "Spider-Man: No Way Home": "https://image.tmdb.org/t/p/w500/1g0dhYtq4Cm9SZw9IQksXvMXRXM.jpg",
    "Doctor Strange: Multiverse of Madness": "https://image.tmdb.org/t/p/w500/9Gtg2DzBhmYamXBS1hKAhiwbBKS.jpg",
    "Thor: Love and Thunder": "https://image.tmdb.org/t/p/w500/pIkRyD18kl4FhoCNQuWxWu5cBLM.jpg",
    "Black Panther: Wakanda Forever": "https://image.tmdb.org/t/p/w500/sv1xJEazXeYqALzczSZ3Ll62omM.jpg",
    "The Incredible Hulk": "https://image.tmdb.org/t/p/w500/gKzYx79y0AQTL4cPjHQaCR2qXQJ.jpg",
    "Captain America: Civil War": "https://image.tmdb.org/t/p/w500/rAGiXaUfPzY7CDd3MwlumK7dGMo.jpg",
    "Avengers: Age of Ultron": "https://image.tmdb.org/t/p/w500/4ssDuvEDkSArWEdyBl2X5EHvYKU.jpg",
    "Avengers: Infinity War": "https://image.tmdb.org/t/p/w500/7WsyChQLEftFiDOVTGkv3hFpyyt.jpg",
    "Avengers: Endgame": "https://image.tmdb.org/t/p/w500/or06FQrDklrcMgNvkQePduJ0D42.jpg",
    "Aliens vs Predator: Requiem": "https://image.tmdb.org/t/p/w500/vfrPSP021cBNSvIO4St3zA6nK18.jpg",
}

def fetch_and_embed_poster(movie_title, poster_url):
    """Download poster image and convert to base64 data URL with retries"""
    max_retries = 3
    timeout = 10
    
    for attempt in range(max_retries):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Referer': 'https://www.themoviedb.org/'
            }
            response = requests.get(poster_url, timeout=timeout, headers=headers)
            
            if response.status_code == 200:
                img = Image.open(io.BytesIO(response.content))
                img = img.convert('RGB')
                buffered = io.BytesIO()
                img.save(buffered, format="JPEG", quality=85)
                img_data = base64.b64encode(buffered.getvalue()).decode()
                data_url = f"data:image/jpeg;base64,{img_data}"
                print(f"[OK] Downloaded: {movie_title}")
                return data_url
        except requests.Timeout:
            if attempt < max_retries - 1:
                print(f"[WARN] Timeout for {movie_title}, retrying... ({attempt+1}/{max_retries})")
                continue
            else:
                print(f"[WARN] Failed to fetch {movie_title}: Connection timeout")
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[WARN] Error fetching {movie_title}, retrying... ({attempt+1}/{max_retries})")
                continue
            else:
                print(f"[WARN] Failed to fetch {movie_title}: {str(e)[:30]}")
    
    return None

# Movie database with genres and features
movies_data = {
    "Avatar": {"genres": "Sci-Fi Action Adventure", "year": 2009, "rating": 7.8},
    "Avatar: The Way of Water": {"genres": "Sci-Fi Action Adventure", "year": 2022, "rating": 7.3},
    "The Dark Knight": {"genres": "Crime Drama Action", "year": 2008, "rating": 9.0},
    "Inception": {"genres": "Sci-Fi Action Thriller", "year": 2010, "rating": 8.8},
    "The Matrix": {"genres": "Sci-Fi Action", "year": 1999, "rating": 8.7},
    "Titanic": {"genres": "Romance Drama", "year": 1997, "rating": 7.8},
    "Interstellar": {"genres": "Sci-Fi Drama Adventure", "year": 2014, "rating": 8.6},
    "The Shawshank Redemption": {"genres": "Drama Crime", "year": 1994, "rating": 9.3},
    "Pulp Fiction": {"genres": "Crime Drama", "year": 1994, "rating": 8.9},
    "Forrest Gump": {"genres": "Comedy Drama Romance", "year": 1994, "rating": 8.8},
    "The Godfather": {"genres": "Crime Drama", "year": 1972, "rating": 9.2},
    "Fight Club": {"genres": "Drama Thriller", "year": 1999, "rating": 8.8},
    "The Lion King": {"genres": "Animation Adventure Drama", "year": 1994, "rating": 8.5},
    "Jurassic Park": {"genres": "Sci-Fi Action Adventure", "year": 1993, "rating": 8.1},
    "The Avengers": {"genres": "Action Adventure Sci-Fi", "year": 2012, "rating": 8.0},
    "Iron Man": {"genres": "Action Sci-Fi Adventure", "year": 2008, "rating": 7.6},
    "Spider-Man": {"genres": "Action Adventure Sci-Fi", "year": 2002, "rating": 7.3},
    "Captain America: The Winter Soldier": {"genres": "Action Adventure Sci-Fi", "year": 2014, "rating": 7.7},
    "Thor": {"genres": "Action Adventure Fantasy", "year": 2011, "rating": 7.0},
    "Black Panther": {"genres": "Action Adventure Sci-Fi", "year": 2018, "rating": 7.3},
    "Guardians of the Galaxy": {"genres": "Action Adventure Comedy", "year": 2014, "rating": 7.6},
    "Doctor Strange": {"genres": "Action Adventure Fantasy", "year": 2016, "rating": 7.5},
    "Ant-Man": {"genres": "Action Adventure Comedy", "year": 2015, "rating": 7.3},
    "Wonder Woman": {"genres": "Action Adventure Fantasy", "year": 2017, "rating": 7.3},
    "Aquaman": {"genres": "Action Adventure Fantasy", "year": 2018, "rating": 6.8},
    "The Flash": {"genres": "Action Adventure Fantasy", "year": 2023, "rating": 6.3},
    "Deadpool": {"genres": "Action Comedy", "year": 2016, "rating": 7.6},
    "Venom": {"genres": "Action Adventure", "year": 2018, "rating": 6.6},
    "Morbius": {"genres": "Action Adventure", "year": 2022, "rating": 5.2},
    "The Dark Knight Rises": {"genres": "Action Crime Drama", "year": 2012, "rating": 8.4},
    "Batman Begins": {"genres": "Action Crime Drama", "year": 2005, "rating": 8.3},
    "Man of Steel": {"genres": "Action Adventure Sci-Fi", "year": 2013, "rating": 6.9},
    "Batman v Superman": {"genres": "Action Adventure", "year": 2016, "rating": 6.2},
    "Justice League": {"genres": "Action Adventure Fantasy", "year": 2017, "rating": 6.1},
    "Zack Snyder's Justice League": {"genres": "Action Adventure Fantasy", "year": 2021, "rating": 7.9},
    "The Suicide Squad": {"genres": "Action Comedy", "year": 2021, "rating": 7.3},
    "Shazam": {"genres": "Action Adventure Comedy", "year": 2019, "rating": 7.0},
    "Black Adam": {"genres": "Action Adventure Fantasy", "year": 2022, "rating": 6.6},
    "Joker": {"genres": "Crime Drama Thriller", "year": 2019, "rating": 8.4},
    "The Batman": {"genres": "Action Crime Drama", "year": 2022, "rating": 7.7},
    "Eternals": {"genres": "Action Adventure Fantasy", "year": 2021, "rating": 6.2},
    "Spider-Man: No Way Home": {"genres": "Action Adventure Sci-Fi", "year": 2021, "rating": 8.3},
    "Doctor Strange: Multiverse of Madness": {"genres": "Action Adventure Fantasy", "year": 2022, "rating": 6.9},
    "Thor: Love and Thunder": {"genres": "Action Adventure Comedy", "year": 2022, "rating": 6.6},
    "Black Panther: Wakanda Forever": {"genres": "Action Adventure Drama", "year": 2022, "rating": 6.9},
    "The Incredible Hulk": {"genres": "Action Adventure Sci-Fi", "year": 2008, "rating": 6.6},
    "Captain America: Civil War": {"genres": "Action Adventure Sci-Fi", "year": 2016, "rating": 7.8},
    "Avengers: Age of Ultron": {"genres": "Action Adventure Sci-Fi", "year": 2015, "rating": 7.3},
    "Avengers: Infinity War": {"genres": "Action Adventure Sci-Fi", "year": 2018, "rating": 8.4},
    "Avengers: Endgame": {"genres": "Action Adventure Sci-Fi", "year": 2019, "rating": 8.4},
    "Aliens vs Predator: Requiem": {"genres": "Action Horror Sci-Fi", "year": 2007, "rating": 5.6},
}

# Create feature vectors using TF-IDF on genres
genres = [movie["genres"] for movie in movies_data.values()]
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(genres)

# Calculate cosine similarity
similarity_matrix = cosine_similarity(tfidf_matrix)

# Create movies dictionary with embedded poster images
print("[INFO] Fetching real movie poster images...")
print("[INFO] This may take a minute on first run...\n")

movies_dict = {}
for i, (movie_title, movie_info) in enumerate(movies_data.items(), 1):
    poster_url = POSTER_URLS.get(movie_title)
    poster_data = None
    
    if poster_url:
        poster_data = fetch_and_embed_poster(movie_title, poster_url)
    
    movies_dict[movie_title] = {
        "title": movie_title,
        "genres": movie_info["genres"],
        "year": movie_info["year"],
        "rating": movie_info["rating"],
        "poster": poster_data
    }
    print(f"[DATA] {i}/{len(movies_data)} movies processed")

# Save to pickle files
print("\n[SAVE] Generating pickle files...")
with open('movies_dict.pkl', 'wb') as f:
    pickle.dump(movies_dict, f)
print(f"[OK] Saved movies_dict.pkl with {len(movies_dict)} movies + embedded posters")

with open('similarity.pkl', 'wb') as f:
    pickle.dump(similarity_matrix, f)
print(f"[OK] Saved similarity.pkl with matrix shape {similarity_matrix.shape}")

# Display sample data
print("\n[DATA] Sample Movies:")
for i, (title, info) in enumerate(list(movies_dict.items())[:5]):
    has_poster = "YES" if info.get('poster') else "NO"
    print(f"  {i+1}. {title}")
    print(f"     Genres: {info['genres']}")
    print(f"     Rating: {info['rating']}/10")
    print(f"     Poster: {has_poster}")

posters_with_images = sum(1 for m in movies_dict.values() if m.get('poster'))
print(f"\n[INFO] Posters with real images: {posters_with_images}/{len(movies_dict)}")
print("\n[DONE] Data generation complete! Ready to run the app.")
