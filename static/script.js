// Movie Recommendation System Frontend
document.addEventListener('DOMContentLoaded', function() {
    const movieInput = document.getElementById('movieInput');
    const recommendBtn = document.getElementById('recommendBtn');
    const searchSuggestions = document.getElementById('searchSuggestions');
    const resultsContent = document.getElementById('resultsContent');

    let debounceTimer;

    // Handle search input with debouncing
    movieInput.addEventListener('input', function(e) {
        clearTimeout(debounceTimer);
        const query = e.target.value.trim();

        if (query.length < 2) {
            searchSuggestions.classList.remove('active');
            return;
        }

        debounceTimer = setTimeout(() => {
            fetchSearchSuggestions(query);
        }, 300);
    });

    // Handle recommendation button click
    recommendBtn.addEventListener('click', function() {
        const movieName = movieInput.value.trim();
        if (movieName) {
            fetchRecommendations(movieName);
        }
    });

    // Handle Enter key press
    movieInput.addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            const movieName = movieInput.value.trim();
            if (movieName) {
                fetchRecommendations(movieName);
            }
        }
    });

    // Close suggestions when clicking outside
    document.addEventListener('click', function(e) {
        if (!e.target.closest('.search-box')) {
            searchSuggestions.classList.remove('active');
        }
    });

    async function fetchSearchSuggestions(query) {
        try {
            const response = await fetch(`/api/search?q=${encodeURIComponent(query)}`);
            const data = await response.json();

            searchSuggestions.innerHTML = '';

            if (data.length > 0) {
                data.forEach(movie => {
                    const suggestionDiv = document.createElement('div');
                    suggestionDiv.className = 'search-suggestion-item';
                    suggestionDiv.textContent = movie;
                    suggestionDiv.addEventListener('click', () => {
                        movieInput.value = movie;
                        searchSuggestions.classList.remove('active');
                        fetchRecommendations(movie);
                    });
                    searchSuggestions.appendChild(suggestionDiv);
                });
                searchSuggestions.classList.add('active');
            }
        } catch (error) {
            console.error('Error fetching suggestions:', error);
        }
    }

    async function fetchRecommendations(movieName) {
        try {
            // Show loading state
            const btnText = recommendBtn.querySelector('.btn-text');
            const btnSpinner = recommendBtn.querySelector('.btn-spinner');
            recommendBtn.disabled = true;
            btnText.style.display = 'none';
            btnSpinner.style.display = 'inline';

            const response = await fetch('/api/recommend', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ movie_title: movieName })
            });

            const data = await response.json();

            if (data.success) {
                displayRecommendations(data);
                searchSuggestions.classList.remove('active');
            } else {
                resultsContent.innerHTML = `
                    <div class="alert alert-danger text-center">
                        <h4>Movie not found</h4>
                        <p>${data.error || 'Please try another movie title.'}</p>
                    </div>
                `;
            }
        } catch (error) {
            console.error('Error fetching recommendations:', error);
            resultsContent.innerHTML = `
                <div class="alert alert-danger text-center">
                    <h4>Error</h4>
                    <p>Failed to fetch recommendations. Please try again.</p>
                </div>
            `;
        } finally {
            // Hide loading state
            const btnText = recommendBtn.querySelector('.btn-text');
            const btnSpinner = recommendBtn.querySelector('.btn-spinner');
            recommendBtn.disabled = false;
            btnText.style.display = 'inline';
            btnSpinner.style.display = 'none';
        }
    }

    function displayRecommendations(data) {
        const recommendationsGrid = document.getElementById('recommendationsGrid');
        if (!recommendationsGrid) {
            // Create the grid if it doesn't exist
            resultsContent.innerHTML = `
                <div class="recommendations-header">
                    <h2>Similar to: ${data.search_movie}</h2>
                    <p>Based on content similarity analysis</p>
                </div>
                <div id="recommendationsGrid" class="recommendations-grid"></div>
            `;
        } else {
            // Update existing header
            const header = resultsContent.querySelector('.recommendations-header');
            if (header) {
                header.innerHTML = `
                    <h2>Similar to: ${data.search_movie}</h2>
                    <p>Based on content similarity analysis</p>
                `;
            }
        }

        const grid = document.getElementById('recommendationsGrid');
        grid.innerHTML = '';

        data.recommendations.forEach((movie) => {
            const movieCard = createMovieCard(movie);
            grid.appendChild(movieCard);
        });

        // Scroll to results
        const resultsSection = document.getElementById('resultsSection');
        setTimeout(() => {
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);
    }

    function createMovieCard(movie) {
        const card = document.createElement('div');
        card.className = 'movie-card fade-in';

        const img = document.createElement('img');
        img.src = movie.poster;
        img.alt = movie.title;
        img.onerror = function() {
            // Fallback if image fails to load - generate placeholder with actual movie title
            const encodedUrl = btoa(`local://placeholder?title=${movie.title}`);
            this.src = `/api/image-proxy?url=${encodedUrl}&title=${encodeURIComponent(movie.title)}`;
        };

        const overlay = document.createElement('div');
        overlay.className = 'movie-overlay';

        const title = document.createElement('div');
        title.className = 'movie-title';
        title.textContent = movie.title;

        const score = document.createElement('div');
        score.className = 'similarity-score';
        score.innerHTML = `⭐ ${formatScore(movie.similarity_score)}% match`;

        overlay.appendChild(title);
        overlay.appendChild(score);

        card.appendChild(img);
        card.appendChild(overlay);

        return card;
    }

    function formatScore(score) {
        return Math.round(score * 100);
    }

    // Prevent form submission on Enter if in search box
    document.querySelector('form')?.addEventListener('submit', function(e) {
        e.preventDefault();
    });
});
