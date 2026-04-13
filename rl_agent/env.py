# rl_agent/env.py
import random

class TutorEnvironment:
    def __init__(self):
        self.state = (0, 0) # (Mastery, Streak)
        
    def reset(self):
        self.state = (0, 0)
        return self.state

    def step(self, action):
        mastery, streak = self.state
        
        # Probabilities of answering correctly based on student mastery vs difficulty
        # mastery 0: Low, 1: Med, 2: High | action 0: Easy, 1: Med, 2: Hard
        success_probs = {
            0: {0: 0.8, 1: 0.4, 2: 0.1},
            1: {0: 0.9, 1: 0.7, 2: 0.4},
            2: {0: 0.99, 1: 0.9, 2: 0.7}
        }
        
        is_correct = random.random() < success_probs[mastery][action]

        # Calculate Reward
        if is_correct:
            reward = [2, 5, 10][action]
            new_streak = min(streak + 1, 3)
            new_mastery = min(mastery + 1, 2) if new_streak >= 2 else mastery
        else:
            reward = [-5, -2, -1][action]
            new_streak = 0
            new_mastery = max(mastery - 1, 0) if action <= mastery else mastery

        self.state = (new_mastery, new_streak)
        done = (self.state == (2, 3)) # Lesson ends when student is expert
        return self.state, reward, done