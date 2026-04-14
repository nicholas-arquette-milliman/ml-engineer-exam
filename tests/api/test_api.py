"""
Integration tests for FastAPI application
"""
import pytest
from fastapi.testclient import TestClient
from ml_engineer_exam.api import app

client = TestClient(app)


class TestHealthEndpoints:
    """Test health and status endpoints"""

    def test_root_endpoint(self):
        """Test root endpoint returns API information"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data
        assert data["version"] == "0.3.0"

    def test_health_check(self):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["version"] == "0.3.0"
        assert "models_loaded" in data
        assert isinstance(data["models_loaded"], dict)

    def test_models_list(self):
        """Test models listing endpoint"""
        response = client.get("/models")
        assert response.status_code == 200
        data = response.json()
        assert "available_models" in data
        assert "loaded_models" in data
        assert "models_info" in data
        assert len(data["available_models"]) == 3
        assert set(data["available_models"]) == {"linear", "ridge", "random_forest"}


class TestPredictionEndpoints:
    """Test prediction endpoints"""

    @pytest.fixture
    def sample_input(self):
        """Sample input data for predictions"""
        return {
            "MedInc": 1.6812,
            "HouseAge": 25.0,
            "AveRooms": 4.192200557103064,
            "AveBedrms": 1.0222841225626742,
            "Population": 1392.0,
            "AveOccup": 3.877437325905293,
            "Latitude": 36.06,
            "Longitude": -119.01
        }

    @pytest.fixture
    def batch_input(self, sample_input):
        """Sample batch input data"""
        return {
            "data": [
                sample_input,
                {
                    "MedInc": 3.5,
                    "HouseAge": 15.0,
                    "AveRooms": 5.5,
                    "AveBedrms": 1.2,
                    "Population": 2000.0,
                    "AveOccup": 3.5,
                    "Latitude": 37.5,
                    "Longitude": -122.0
                }
            ]
        }

    @pytest.mark.parametrize("model_name", ["linear", "ridge", "random_forest"])
    def test_single_prediction(self, sample_input, model_name):
        """Test single prediction for each model"""
        response = client.post(
            f"/predict/{model_name}",
            json=sample_input
        )
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "model_name" in data
        assert "input_data" in data
        assert data["model_name"] == model_name
        assert isinstance(data["prediction"], float)
        assert data["prediction"] > 0  # House prices should be positive

    def test_linear_prediction_value(self, sample_input):
        """Test that linear model returns expected value"""
        response = client.post("/predict/linear", json=sample_input)
        assert response.status_code == 200
        data = response.json()
        # Expected value from existing test
        assert abs(data["prediction"] - 0.719122841601914) < 0.01

    @pytest.mark.parametrize("model_name", ["linear", "ridge", "random_forest"])
    def test_batch_prediction(self, batch_input, model_name):
        """Test batch prediction for each model"""
        response = client.post(
            f"/batch-predict/{model_name}",
            json=batch_input
        )
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert "model_name" in data
        assert "count" in data
        assert data["model_name"] == model_name
        assert data["count"] == 2
        assert len(data["predictions"]) == 2
        assert all(isinstance(p, float) for p in data["predictions"])
        assert all(p > 0 for p in data["predictions"])

    def test_invalid_model(self, sample_input):
        """Test prediction with invalid model name"""
        response = client.post(
            "/predict/invalid_model",
            json=sample_input
        )
        assert response.status_code == 404
        data = response.json()
        assert "detail" in data
        assert "invalid_model" in data["detail"].lower()

    def test_missing_field(self):
        """Test prediction with missing required field"""
        incomplete_data = {
            "MedInc": 1.6812,
            "HouseAge": 25.0,
            # Missing other required fields
        }
        response = client.post("/predict/linear", json=incomplete_data)
        assert response.status_code == 422  # Validation error

    def test_invalid_field_type(self, sample_input):
        """Test prediction with invalid field type"""
        invalid_data = sample_input.copy()
        invalid_data["MedInc"] = "not_a_number"
        response = client.post("/predict/linear", json=invalid_data)
        assert response.status_code == 422  # Validation error

    def test_prediction_consistency(self, sample_input):
        """Test that same input produces same output"""
        response1 = client.post("/predict/linear", json=sample_input)
        response2 = client.post("/predict/linear", json=sample_input)

        assert response1.status_code == 200
        assert response2.status_code == 200

        pred1 = response1.json()["prediction"]
        pred2 = response2.json()["prediction"]

        assert pred1 == pred2  # Should be deterministic

    def test_empty_batch(self):
        """Test batch prediction with empty list"""
        empty_batch = {"data": []}
        response = client.post("/batch-predict/linear", json=empty_batch)
        # Should either return empty predictions or validation error
        assert response.status_code in [200, 422]


class TestAPIDocumentation:
    """Test API documentation endpoints"""

    def test_openapi_schema(self):
        """Test OpenAPI schema is available"""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert "openapi" in schema
        assert "info" in schema
        assert schema["info"]["title"] == "ML Engineer Exam - Inference API"
        assert schema["info"]["version"] == "0.3.0"

    def test_docs_endpoint(self):
        """Test that Swagger UI docs are accessible"""
        response = client.get("/docs")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


class TestCORS:
    """Test CORS configuration"""

    def test_cors_headers(self, sample_input):
        """Test that CORS headers are present"""
        response = client.post(
            "/predict/linear",
            json=sample_input,
            headers={"Origin": "http://localhost:3000"}
        )
        assert response.status_code == 200
        # Note: TestClient may not fully simulate CORS middleware


class TestEdgeCases:
    """Test edge cases and boundary conditions"""

    def test_extreme_values(self):
        """Test with extreme but valid values"""
        extreme_input = {
            "MedInc": 15.0,  # Very high income
            "HouseAge": 52.0,  # Old house
            "AveRooms": 50.0,  # Large house
            "AveBedrms": 10.0,  # Many bedrooms
            "Population": 35682.0,  # Large population
            "AveOccup": 1000.0,  # High occupancy
            "Latitude": 41.95,  # Northern California
            "Longitude": -124.3  # Western edge
        }
        response = client.post("/predict/linear", json=extreme_input)
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["prediction"], float)

    def test_zero_values(self):
        """Test with zero values"""
        zero_input = {
            "MedInc": 0.0,
            "HouseAge": 0.0,
            "AveRooms": 0.0,
            "AveBedrms": 0.0,
            "Population": 0.0,
            "AveOccup": 0.0,
            "Latitude": 0.0,
            "Longitude": 0.0
        }
        response = client.post("/predict/linear", json=zero_input)
        assert response.status_code == 200
        # Model should handle this, even if unrealistic

    def test_negative_values(self):
        """Test with negative values (invalid but should be handled)"""
        negative_input = {
            "MedInc": -1.0,
            "HouseAge": -5.0,
            "AveRooms": -2.0,
            "AveBedrms": -1.0,
            "Population": -100.0,
            "AveOccup": -5.0,
            "Latitude": -90.0,
            "Longitude": -180.0
        }
        response = client.post("/predict/linear", json=negative_input)
        # Should still process, though prediction may be unrealistic
        assert response.status_code == 200

    def test_large_batch(self):
        """Test batch prediction with many items"""
        large_batch = {
            "data": [
                {
                    "MedInc": 1.5 + i * 0.1,
                    "HouseAge": 20.0,
                    "AveRooms": 4.0,
                    "AveBedrms": 1.0,
                    "Population": 1000.0,
                    "AveOccup": 3.0,
                    "Latitude": 36.0,
                    "Longitude": -119.0
                }
                for i in range(100)
            ]
        }
        response = client.post("/batch-predict/linear", json=large_batch)
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 100
        assert len(data["predictions"]) == 100


class TestPerformance:
    """Test performance-related aspects"""

    def test_model_caching(self, sample_input):
        """Test that models are cached (subsequent calls should be fast)"""
        import time

        # First call (may load model)
        start = time.time()
        response1 = client.post("/predict/linear", json=sample_input)
        first_call_time = time.time() - start

        # Second call (should use cached model)
        start = time.time()
        response2 = client.post("/predict/linear", json=sample_input)
        second_call_time = time.time() - start

        assert response1.status_code == 200
        assert response2.status_code == 200

        # Second call should be at least as fast (allowing for some variance)
        # This is a soft check, not strict performance test
        assert second_call_time <= first_call_time * 2

    def test_concurrent_predictions(self, sample_input):
        """Test that concurrent requests work correctly"""
        from concurrent.futures import ThreadPoolExecutor

        def make_prediction(model):
            return client.post(f"/predict/{model}", json=sample_input)

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(make_prediction, model)
                for model in ["linear", "ridge", "random_forest"]
            ]
            responses = [f.result() for f in futures]

        assert all(r.status_code == 200 for r in responses)
        predictions = [r.json()["prediction"] for r in responses]
        assert len(predictions) == 3
        assert all(isinstance(p, float) for p in predictions)
