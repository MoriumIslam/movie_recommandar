# MovieFlix - Netflix-Style Movie Recommendation Web Application

A production-ready, full-stack movie recommendation web application built with Flask, Machine Learning, and a modern Netflix-inspired UI. Powered by content-based collaborative filtering using cosine similarity.

## 🎯 Features

- **AI-Powered Recommendations**: Content-based recommendation system using pre-trained ML models
- **Netflix-Inspired UI**: Beautiful dark theme with smooth animations and hover effects
- **Responsive Design**: Fully mobile-friendly interface that works on all devices
- **Dynamic Poster Fetching**: Real movie posters from TMDB API
- **Search Suggestions**: Autocomplete suggestions while typing
- **Fast & Smooth**: Optimized performance with instant recommendations
- **Production-Ready**: Fully configured for Render deployment

## 📋 Project Structure

```
movie-recommender/
├── app.py                      # Flask backend application
├── movies_dict.pkl             # Pre-trained movies database
├── similarity.pkl              # Pre-trained similarity matrix
├── requirements.txt            # Python dependencies
├── Procfile                    # Render deployment configuration
├── runtime.txt                 # Python version specification
├── .env.example               # Environment variables template
│
├── templates/
│   └── index.html             # Main HTML template
│
└── static/
    ├── style.css              # CSS styling (Netflix-inspired)
    └── script.js              # Frontend JavaScript
```

## 🛠️ Installation

### Prerequisites
- Python 3.11 or higher
- pip (Python package manager)
- TMDB API Key (optional, for movie posters)

### Local Setup

1. **Clone/Download the project**
   ```bash
   cd movie-recommender
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Copy the example file
   cp .env.example .env
   
   # Edit .env and add your TMDB API key
   # TMDB_API_KEY=your_key_here
   ```
   
   **Optional**: Get a free TMDB API key from [https://www.themoviedb.org/settings/api](https://www.themoviedb.org/settings/api)

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Open in browser**
   ```
   http://localhost:5000
   ```

## 🚀 Deployment on Render

### Step-by-Step Guide

1. **Create a Render Account**
   - Go to [https://render.com](https://render.com)
   - Sign up with GitHub or email

2. **Push Your Code to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/yourusername/movie-recommender.git
   git push -u origin main
   ```

3. **Create a New Web Service on Render**
   - Click "New +" → "Web Service"
   - Connect your GitHub repository
   - Select the repository
   - Configure as follows:
     - **Name**: movie-recommender
     - **Region**: Select nearest region
     - **Branch**: main
     - **Runtime**: Python 3
     - **Build Command**: `pip install -r requirements.txt`
     - **Start Command**: `gunicorn app:app`

4. **Set Environment Variables**
   - In the Render dashboard, go to Environment
   - Add the following:
     ```
     TMDB_API_KEY=your_tmdb_api_key
     FLASK_ENV=production
     PORT=5000
     ```

5. **Deploy**
   - Click "Create Web Service"
   - Render will automatically deploy your application
   - Your app will be available at: `https://your-app-name.onrender.com`

**Note**: First deployment may take 3-5 minutes. Render may put your app to sleep if unused for 15 minutes on the free tier.

## 📖 How It Works

### Recommendation Algorithm

1. **User Input**: User enters a movie name
2. **Movie Lookup**: System finds the exact movie in the database
3. **Similarity Calculation**: Uses pre-trained cosine similarity matrix
4. **Ranking**: Sorts movies by similarity score (highest first)
5. **Display**: Shows top 5 recommendations with posters and scores

### Data Flow

```
User Input → Search Movie → Calculate Similarity 
→ Sort & Filter → Fetch Posters → Display Results
```

## 🎨 Customization

### Colors
Edit the CSS variables in `static/style.css`:
```css
:root {
    --primary-color: #e50914;      /* Netflix Red */
    --secondary-color: #221f1f;
    --dark-bg: #0f0f0f;
}
```

### Recommendations Count
Change in `app.py` (recommend_movies function):
```python
def recommend_movies(movie_name, num_recommendations=10):  # Change from 5
```

### Poster Placeholder
If TMDB API is not available, posters will show a placeholder image.

## 🔐 Security

- API keys stored in environment variables
- No sensitive data hardcoded
- Input validation for search queries
- Error handling for API failures
- HTTPS ready for production

## 🐛 Troubleshooting

### "Movie not found" error
- Check exact spelling of movie name
- The database only contains movies in the ML model
- Try partial names (e.g., "Dark" instead of "The Dark Knight")

### Posters not loading
- Ensure TMDB_API_KEY is set correctly
- Check internet connection
- API might be rate-limited; wait a few minutes

### Slow loading on Render
- Free tier may have limited resources
- First request takes longer (cold start)
- Upgrade to paid tier for consistent performance

## 📊 Database

- **Total Movies**: Loaded from `movies_dict.pkl`
- **Similarity Matrix**: Pre-trained using content-based features
- **Update Frequency**: Pickle files are static (created during training)

## 🤝 API Endpoints

### Get Recommendations
```
POST /api/recommend
Content-Type: application/json

{
    "movie_name": "The Shawshank Redemption"
}

Response:
{
    "success": true,
    "search_movie": "The Shawshank Redemption",
    "recommendations": [
        {
            "title": "The Green Mile",
            "poster": "https://...",
            "similarity_score": 0.95
        },
        ...
    ]
}
```

### Search Movies
```
GET /api/search?q=the%20dark
Response: {"matches": ["The Dark Knight", "The Dark Knight Rises", ...]}
```

### Health Check
```
GET /api/health
Response: {"status": "healthy", "model_loaded": true}
```

## 📝 Environment Variables

```
TMDB_API_KEY      # TMDB API key for fetching posters (optional)
FLASK_ENV         # Set to 'production' for production deployment
PORT              # Server port (default: 5000)
```

## 🎬 Technology Stack

**Backend**
- Flask 3.0.0
- Python 3.11
- Pandas, NumPy, Scikit-learn
- Gunicorn (WSGI server)

**Frontend**
- HTML5
- CSS3 (with animations)
- Vanilla JavaScript
- Bootstrap 5

**External APIs**
- TMDB API (Movie Posters)

**Deployment**
- Render (Platform as a Service)

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- TMDB for movie data and posters API
- Bootstrap for responsive grid system
- Render for free hosting platform

## 💡 Future Enhancements

- [ ] User authentication & watchlist
- [ ] User ratings & personalized recommendations
- [ ] Genre filtering
- [ ] Movie details modal (plot, cast, etc.)
- [ ] Similar directors/actors section
- [ ] Recommendation history
- [ ] Admin panel for ML model updates

## 📧 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review the code comments
3. Check Render logs for deployment issues

---

**Happy Movie Hunting! 🍿🎭**
# movie_recommandar
