"""
Netflix-Style Movie Recommendation Web Application
Backend: Flask with ML-based recommendations using cosine similarity
"""

import os
import pickle
import pandas as pd
import requests
import base64
from io import BytesIO
from flask import Flask, render_template, request, jsonify, send_file
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Configuration
TMDB_API_KEY = os.getenv('TMDB_API_KEY', '')
TMDB_BASE_URL = 'https://api.themoviedb.org/3'

# Global variables for loaded ML models
movies_dict = None
similarity_matrix = None
movies_list = None

# Hardcoded TMDB poster database for popular movies (verified correct paths)
POSTER_DATABASE = {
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
    "Black Panther: Wakanda Forever": "https://image.tmdb.org/t/p/w500/sv1xJUazXeYqALzczSZ3Ll62omM.jpg",
    "The Incredible Hulk": "https://image.tmdb.org/t/p/w500/gKzYx79y0AQTL4cPjHQaCR2qXQJ.jpg",
    "Captain America: Civil War": "https://image.tmdb.org/t/p/w500/rAGiXaUfPzY7CDd3MwlumK7dGMo.jpg",
    "Avengers: Age of Ultron": "https://image.tmdb.org/t/p/w500/4ssDuvEDkSArWEdyBl2X5EHvYKU.jpg",
    "Avengers: Infinity War": "https://image.tmdb.org/t/p/w500/7WsyChQLEftFiDOVTGkv3hFpyyt.jpg",
    "Avengers: Endgame": "https://image.tmdb.org/t/p/w500/or06FQrDklrcMgNvkQePduJ0D42.jpg",
    "Aliens vs Predator: Requiem": "https://image.tmdb.org/t/p/w500/vfrPSP021cBNSvIO4St3zA6nK18.jpg",
}


def load_models():
    """Load ML models from pickle files"""
    global movies_dict, similarity_matrix, movies_list
    try:
        with open('movies_dict.pkl', 'rb') as f:
            movies_dict = pickle.load(f)
        with open('similarity.pkl', 'rb') as f:
            similarity_matrix = pickle.load(f)
        
        movies_list = pd.DataFrame(movies_dict).T
        print("✅ ML Models loaded successfully")
        print(f"📊 Total movies in database: {len(movies_list)}")
        if len(movies_list) > 0:
            sample_movies = movies_list.index[:3].tolist()
            print(f"🎬 Sample movies: {sample_movies}")
    except FileNotFoundError:
        print("❌ Error: movies_dict.pkl or similarity.pkl not found!")
        movies_dict = {}
        movies_list = pd.DataFrame()


def get_movie_poster(movie_title):
    """Get poster for a movie from the loaded pickle data"""
    if movies_dict and movie_title in movies_dict:
        poster_data = movies_dict[movie_title].get('poster')
        if poster_data:
            return poster_data
    # Fallback to placeholder if no poster found
    return f"local://placeholder?title={movie_title}"


def recommend_movies(movie_name, num_recommendations=5):
    """Get movie recommendations using cosine similarity"""
    try:
        # Find the movie in the database
        if movie_name not in movies_list.index:
            return None
        
        # Get similarity scores for this movie
        movie_index = movies_list.index.get_loc(movie_name)
        sim_scores = list(enumerate(similarity_matrix[movie_index]))
        
        # Sort by similarity score in descending order
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top recommendations (excluding the movie itself)
        recommendations = sim_scores[1:num_recommendations+1]
        
        # Build recommendation list
        recommended_movies = []
        for idx, score in recommendations:
            movie_title = movies_list.index[idx]
            poster_url = get_movie_poster(movie_title)
            
            recommended_movies.append({
                'title': movie_title,
                'poster': poster_url,
                'similarity_score': float(score)
            })
        
        return recommended_movies
    except Exception as e:
        print(f"❌ Recommendation error: {e}")
        return None


@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/api/search', methods=['GET'])
def search():
    """Search for movies"""
    query = request.args.get('q', '').strip().lower()
    
    if not query or len(query) < 2:
        return jsonify([]), 200
    
    # Search in movies list
    matching_movies = [movie for movie in movies_list.index if query in movie.lower()]
    
    return jsonify(matching_movies[:10]), 200


@app.route('/api/recommend', methods=['POST'])
def get_recommendations():
    """Get movie recommendations"""
    try:
        data = request.get_json()
        movie_name = data.get('movie_title', '').strip()
        
        if not movie_name:
            return jsonify({
                'success': False,
                'error': 'Movie title required'
            }), 400
        
        # Get recommendations
        recommendations = recommend_movies(movie_name, num_recommendations=5)
        
        if recommendations is None:
            return jsonify({
                'success': False,
                'error': 'Movie not found'
            }), 404
        
        # Return recommendations with embedded poster data URLs
        return jsonify({
            'success': True,
            'search_movie': movie_name,
            'recommendations': recommendations
        }), 200
    
    except Exception as e:
        print(f"[WARN] API Error: {e}")
        return jsonify({
            'success': False,
            'error': 'Server error occurred'
        }), 500


@app.route('/api/image-proxy', methods=['GET'])
def image_proxy():
    """
    Image proxy endpoint to serve images through the Flask server
    This bypasses CORS/ORB issues completely by serving images from the server
    
    Query params:
    - url: base64-encoded image URL
    - title: movie title (for logging/placeholder generation)
    """
    try:
        encoded_url = request.args.get('url', '')
        movie_title = request.args.get('title', 'Unknown')
        
        if not encoded_url:
            return jsonify({
                'success': False,
                'error': 'URL parameter required'
            }), 400
        
        # Decode the URL
        try:
            poster_url = base64.b64decode(encoded_url).decode()
        except:
            return jsonify({
                'success': False,
                'error': 'Invalid URL encoding'
            }), 400
        
        # Handle local placeholder requests
        if poster_url.startswith('local://placeholder'):
            # Create a placeholder image server-side
            poster_colors = [
                (255, 107, 107),    # FF6B6B
                (78, 205, 196),     # 4ECDC4
                (69, 183, 209),     # 45B7D1
                (255, 160, 122),    # FFA07A
                (152, 216, 200),    # 98D8C8
                (247, 220, 111),    # F7DC6F
                (187, 143, 206),    # BB8FCE
                (133, 193, 226),    # 85C1E2
                (248, 177, 149),    # F8B195
                (199, 206, 234),    # C7CEEA
            ]
            
            color_idx = hash(movie_title) % len(poster_colors)
            bg_color = poster_colors[color_idx]
            
            # Create image
            img = Image.new('RGB', (500, 750), bg_color)
            draw = ImageDraw.Draw(img)
            
            # Add movie title text
            title_text = movie_title[:40] if len(movie_title) > 40 else movie_title
            
            try:
                # Try to use Arial font
                font = ImageFont.truetype("arial.ttf", 32)
            except:
                try:
                    # Try alternative font paths
                    font = ImageFont.truetype("C:\\Windows\\Fonts\\arial.ttf", 32)
                except:
                    # Fallback to default font
                    font = ImageFont.load_default()
            
            # Draw text in center with wrapping
            bbox = draw.textbbox((0, 0), title_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            x = (500 - text_width) // 2
            y = (750 - text_height) // 2
            
            # Draw text with white color and a shadow
            draw.text((x+2, y+2), title_text, fill=(0, 0, 0), font=font)
            draw.text((x, y), title_text, fill=(255, 255, 255), font=font)
            
            # Save to BytesIO
            img_io = BytesIO()
            img.save(img_io, 'PNG')
            img_io.seek(0)
            
            return send_file(
                img_io,
                mimetype='image/png',
                as_attachment=False
            )
        
        # Fetch the image from the URL
        try:
            response = requests.get(poster_url, timeout=10)
            response.raise_for_status()
            
            # Get the content type from the response
            content_type = response.headers.get('content-type', 'image/jpeg')
            
            # Return the image as a file
            return send_file(
                BytesIO(response.content),
                mimetype=content_type,
                as_attachment=False
            )
        except Exception as e:
            print(f"⚠️  Error fetching image for {movie_title}: {str(e)[:40]}")
            # Generate a server-side placeholder as fallback
            poster_colors = [
                (255, 107, 107),    # FF6B6B
                (78, 205, 196),     # 4ECDC4
                (69, 183, 209),     # 45B7D1
                (255, 160, 122),    # FFA07A
                (152, 216, 200),    # 98D8C8
                (247, 220, 111),    # F7DC6F
                (187, 143, 206),    # BB8FCE
                (133, 193, 226),    # 85C1E2
                (248, 177, 149),    # F8B195
                (199, 206, 234),    # C7CEEA
            ]
            
            color_idx = hash(movie_title) % len(poster_colors)
            bg_color = poster_colors[color_idx]
            
            img = Image.new('RGB', (500, 750), bg_color)
            draw = ImageDraw.Draw(img)
            
            title_text = movie_title[:40] if len(movie_title) > 40 else movie_title
            
            try:
                font = ImageFont.truetype("arial.ttf", 32)
            except:
                try:
                    font = ImageFont.truetype("C:\\Windows\\Fonts\\arial.ttf", 32)
                except:
                    font = ImageFont.load_default()
            
            bbox = draw.textbbox((0, 0), title_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            x = (500 - text_width) // 2
            y = (750 - text_height) // 2
            
            draw.text((x+2, y+2), title_text, fill=(0, 0, 0), font=font)
            draw.text((x, y), title_text, fill=(255, 255, 255), font=font)
            
            img_io = BytesIO()
            img.save(img_io, 'PNG')
            img_io.seek(0)
            
            return send_file(
                img_io,
                mimetype='image/png',
                as_attachment=False
            )
    
    except Exception as e:
        print(f"❌ Image Proxy Error: {e}")
        import traceback
        traceback.print_exc()
        
        # Return a 1x1 transparent PNG as final fallback
        transparent_png = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82'
        return send_file(
            BytesIO(transparent_png),
            mimetype='image/png',
            as_attachment=False
        )


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint for deployment"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': movies_dict is not None
    }), 200


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


if __name__ == '__main__':
    load_models()
    print("\n🎬 Netflix-Style Movie Recommender Starting...")
    print("🌐 Server running on port 5000")
    print("🔧 Debug mode: False\n")
    app.run(host='0.0.0.0', port=5000, debug=False)