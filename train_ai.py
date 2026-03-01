import gym
import numpy as np
import tensorflow as tf

# Create the BlockBlast environment (it should be recognized now after registration)
env = gym.make("BlockBlast-v0")

# Define the AI model (a simple neural network in this case)
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=env.observation_space.shape),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(24, activation='relu'),
    tf.keras.layers.Dense(env.action_space.n, activation='linear')
])

# Define the optimizer and loss function
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
loss_fn = tf.keras.losses.MeanSquaredError()

# Function to predict actions based on the state
def predict(state):
    state = np.expand_dims(state, axis=0)  # Add batch dimension
    return model(state)

# Training loop (simplified)
for episode in range(1000):
    state = env.reset()
    done = False
    total_reward = 0
    
    while not done:
        # Predict Q-values for each action
        q_values = predict(state)
        action = np.argmax(q_values)  # Choose action with the highest Q-value

        # Take the action and observe the next state and reward
        next_state, reward, done, _ = env.step(action)
        total_reward += reward
        
        # Calculate the target Q-value (for simplicity, we are using reward as the target)
        target = reward + 0.99 * np.max(predict(next_state))  # Discounted future reward
        
        with tf.GradientTape() as tape:
            q_values = predict(state)
            loss = loss_fn(target, q_values[0][action])
        
        # Backpropagate and update the model weights
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        
        # Update state for next iteration
        state = next_state
    
    print(f"Episode {episode + 1} - Total Reward: {total_reward}")
