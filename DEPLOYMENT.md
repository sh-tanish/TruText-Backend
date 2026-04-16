# TruText Backend - AI Text Detection API

A Flask API that detects whether text is AI-generated or human-written using machine learning.

## 🚀 Deployment on Render

### Quick Deploy

1. **Fork/Clone this repository**

2. **Create a new Web Service on Render:**
   - Go to [Render Dashboard](https://dashboard.render.com/)
   - Click "New +" → "Web Service"
   - Connect your GitHub repository
   - Use these settings:
     - **Name:** `trutext-backend` (or your choice)
     - **Environment:** `Python`
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `gunicorn app:app`
     - **Instance Type:** Free (or paid for better performance)

3. **Deploy!** Render will automatically:
   - Install dependencies
   - Download the ML model from Dropbox
   - Download NLTK data
   - Start the server

### Environment Variables (Optional)

No environment variables required for basic deployment.

## 📡 API Endpoints

### Health Check
```bash
GET /
```

**Response:**
```json
{
  "message": "AI vs Human Text Classification API",
  "status": "running",
  "model_loaded": true
}
```

### Predict Text
```bash
POST /predict
Content-Type: application/json

{
  "text": "Your text to analyze here"
}
```

**Response:**
```json
{
  "label": "Yes",  // "Yes" for AI-generated, "No" for human-written
  "prob": 0.85     // Probability that it's AI-generated (0-1)
}
```

## 🧪 Testing Your Deployment

After deployment, test with curl:

```bash
# Health check
curl https://your-app-name.onrender.com/

# Prediction
curl -X POST https://your-app-name.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Machine learning algorithms can analyze patterns in data."}'
```

## 🛠️ Local Development

1. **Clone the repository:**
```bash
git clone https://github.com/chaudhary64/TruText-Backend.git
cd TruText-Backend
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run the app:**
```bash
python app.py
```

The app will automatically download the model on first run.

## 📦 Features

- ✅ Automatic model downloading from Dropbox
- ✅ Text preprocessing (stopword removal, punctuation cleaning)
- ✅ CORS enabled for cross-origin requests
- ✅ Comprehensive logging
- ✅ Error handling
- ✅ Production-ready with Gunicorn

## 🔧 Tech Stack

- **Framework:** Flask
- **ML Model:** Logistic Regression (scikit-learn)
- **Text Processing:** NLTK
- **Server:** Gunicorn (production)
- **Deployment:** Render

## 📊 Model Information

- **Type:** Logistic Regression
- **Task:** Binary text classification
- **Classes:** 
  - 0 = Human-written
  - 1 = AI-generated
- **Preprocessing:** 
  - Removes newlines and quotes
  - Removes punctuation
  - Tokenization
  - Stopword removal

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

MIT License

## 📞 Support

For issues or questions, please open an issue on GitHub.
