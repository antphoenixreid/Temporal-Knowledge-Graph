from stonesoup.models.transition.linear import ConstantVelocity
from stonesoup.types.state import State, GaussianState
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.updater.kalman import KalmanUpdater
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.sensor.sensor import Sensor
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.track import Track
from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel

import numpy as np
from datetime import datetime, timedelta

import temporal_knowledge_graph

# Define the sensor class
class SimpleSensor(Sensor):
    # Define the measurement_model as a class property
    measurement_model = LinearGaussian(ndim_state=4, mapping=(0,2), noise_covar=np.eye(2))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def measure(self, ground_truth, noise=True):
        """Generate a measurement from a ground truth state"""
        # The measurement model mapping is (0,2), so the measurement should be 2D
        measurement = self.measurement_model.function(ground_truth) + (np.random.randn(2, 1) if noise else 0)
        return Detection(state_vector=measurement, timestamp=ground_truth.timestamp)
    
# Define the state transition model (constant velocity) for 2D
transition_model = CombinedLinearGaussianTransitionModel([ConstantVelocity(noise_diff_coeff=0.1), ConstantVelocity(noise_diff_coeff=0.1)])

# Define the Kalman filter components
predictor = KalmanPredictor(transition_model)
sensor = SimpleSensor()
updater = KalmanUpdater(sensor.measurement_model)

# Simulate Sensor Data

# Create a ground truth path
start_time = datetime.now()
ground_truth_states = [State(state_vector=np.array([[1.0], [1.0], [0.0], [0.0]]), timestamp=start_time + timedelta(seconds=i)) for i in range(10)] # Initial position and velocity

# Generate measurements from the sensor 
measurements = [sensor.measure(state) for state in ground_truth_states] # Generate 10 measurements

# Initialize the track with a GaussianState object
track = Track([GaussianState(state_vector=np.array([[0.0], [0.0], [0.0], [0.0]]), covar=np.diag([1.0, 1.0, 1.0, 1.0]), timestamp=start_time)])

# Iterate through the measurements and update the track
for measurement in measurements:
    # Predict state
    prediction = predictor.predict(track[-1], timestamp=measurement.timestamp)

    # Create hypothesis
    hypothesis = SingleHypothesis(prediction, measurement)

    # Update track
    updated_state = updater.update(hypothesis)
    track.append(updated_state)

# Example implementation
dtkg = temporal_knowledge_graph.DynamicTemporalKnowledgeGraph()
measurements_id = []

# Populate DTKG
for measurement in measurements:
    measurements_id.append(dtkg.add_sensor_reading("sensor_0", "position", measurement.state_vector.flatten().tolist(), measurement.timestamp.timestamp()))

for i, state in enumerate(track[1:]): # Skip first state as it's the initial
    dtkg.add_stonesoup_state(state, inputs=[measurements_id[i]]) # Link to sensor input

# Output dataframe
dtkg.visualize_graph()