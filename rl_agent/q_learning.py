# rl_agent/q_learning.py
import numpy as np
import pickle
import random

class QLearningAgent:
    def __init__(self, actions=[0, 1, 2], alpha=0.1, gamma=0.9, epsilon=0.1):
        self.q_table = {} # Key: (mastery, streak), Value: [q_easy, q_med, q_hard]
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_q_values(self, state):
        # If the student state (mastery, streak) hasn't been seen, initialize with 0s
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
        return self.q_table[state]

    def choose_action(self, state):
        # Epsilon-greedy strategy: exploration vs exploitation
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        return int(np.argmax(self.get_q_values(state)))

    def learn(self, state, action, reward, next_state):
        old_q = self.get_q_values(state)[action]
        next_max = np.max(self.get_q_values(next_state))
        
        # Bellman Equation update
        new_q = old_q + self.alpha * (reward + self.gamma * next_max - old_q)
        self.q_table[state][action] = new_q

    def save(self, path="models/q_table.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, path="models/q_table.pkl"):
        try:
            with open(path, "rb") as f:
                self.q_table = pickle.load(f)
        except FileNotFoundError:
            print("No pre-trained model found. Starting from scratch.")