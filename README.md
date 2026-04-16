# AI vs Human Text Classification API

A Flask API for classifying text as AI-generated or human-written using a pre-trained machine learning model.

## Features

- **RESTful API** with JSON endpoints
- **Cross-Origin Resource Sharing (CORS)** support
- **Multiple prediction modes**: Basic prediction and probability scores
- **Error handling** and input validation
- **Web interface** for testing
- **Python client** for programmatic access

## Project Structure

```
TruText_Flask/
├── models/
│   └── ai_vs_human_model.joblib    # Your trained model
├── app.py                          # Flask application
├── requirements.txt                # Python dependencies
├── test_client.html               # Web interface for testing
├── client_example.py              # Python client example
└── README.md                      # This file
```

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure your model is in the correct location:**
   - Place your trained model at `models/ai_vs_human_model.joblib`

## Running the API

1. **Start the Flask server:**
   ```bash
   python app.py
   ```

2. **The API will be available at:**
   - `http://localhost:5000`

## API Endpoints

### 1. Health Check
- **GET** `/`
- Returns server status and model loading information

### 2. Text Prediction
- **POST** `/predict`
- **Body:** `{"texts": ["text1", "text2", ...]}` or `{"text": "single text"}`
- **Returns:** `{"predictions": [0, 1, ...], "count": 2}`
  - `0` = Human-written
  - `1` = AI-generated

### 3. Probability Prediction
- **POST** `/predict_proba`
- **Body:** `{"texts": ["text1", "text2", ...]}` or `{"text": "single text"}`
- **Returns:** `{"probabilities": [[human_prob, ai_prob], ...], "count": 1}`

## Usage Examples

### JavaScript (Browser)
```javascript
// Single text prediction
fetch("http://localhost:5000/predict", {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({text: "Your text here"})
})
.then(response => response.json())
.then(data => console.log(data.predictions[0])); // 0 or 1

// Probability prediction
fetch("http://localhost:5000/predict_proba", {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({text: "Your text here"})
})
.then(response => response.json())
.then(data => console.log(data.probabilities[0])); // [human_prob, ai_prob]
```

### Python
```python
import requests

# Prediction
response = requests.post("http://localhost:5000/predict", 
    json={"texts": ["Your text here"]})
result = response.json()
print(result["predictions"][0])  # 0 or 1

# Probabilities
response = requests.post("http://localhost:5000/predict_proba", 
    json={"texts": ["Your text here"]})
result = response.json()
print(result["probabilities"][0])  # [human_prob, ai_prob]
```

### cURL
```bash
# Prediction
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Your text here"]}'

# Probabilities  
curl -X POST http://localhost:5000/predict_proba \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Your text here"]}'
```

## Testing

### Web Interface
1. Open `test_client.html` in your browser
2. Enter text and click "Predict: AI or Human?"
3. Try the example texts provided

### Python Client
```bash
python client_example.py
```

## Error Handling

The API includes comprehensive error handling for:
- Missing or invalid JSON data
- Empty text inputs
- Model loading failures
- Server errors

Error responses follow this format:
```json
{
  "error": "Description of the error"
}
```

## Model Requirements

Your model (`ai_vs_human_model.joblib`) should:
- Be a scikit-learn compatible model with a `predict()` method
- Return `0` for human-written text and `1` for AI-generated text
- Optionally support `predict_proba()` for probability scores

## Configuration

### Environment Variables
- `FLASK_ENV`: Set to `development` for debug mode
- `FLASK_PORT`: Change the port (default: 5000)

### CORS
CORS is enabled for all origins. To restrict access, modify the CORS configuration in `app.py`.

## Deployment

For production deployment:

1. **Disable debug mode** in `app.py`:
   ```python
   app.run(debug=False, host="0.0.0.0", port=5000)
   ```

2. **Use a production WSGI server** like Gunicorn:
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 app:app
   ```

3. **Consider using environment variables** for configuration

## License

This project is open source and available under the MIT License.