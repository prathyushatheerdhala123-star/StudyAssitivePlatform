# main.py
import os
from rl_agent.q_learning import QLearningAgent
from rl_agent.env import TutorEnvironment

def train_tutor():
    # 1. Initialize
    env = TutorEnvironment()
    agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=0.2)
    
    episodes = 10000
    print(f"🚀 Training RL Agent for {episodes} episodes...")

    for i in range(episodes):
        state = env.reset()
        done = False
        
        while not done:
            # Agent chooses difficulty (0, 1, or 2)
            action = agent.choose_action(state)
            
            # Environment simulates student response
            next_state, reward, done = env.step(action)
            
            # Agent learns from the outcome
            agent.learn(state, action, reward, next_state)
            
            state = next_state
        
        if (i + 1) % 2000 == 0:
            print(f"Completed {i+1} episodes...")

    # 2. Save the brain
    os.makedirs('models', exist_ok=True)
    agent.save("models/q_table.pkl")
    print("✅ Training complete. Q-Table saved to models/q_table.pkl")

if __name__ == "__main__":
    train_tutor()