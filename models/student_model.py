# models/student_model.py

class StudentModel:
    def __init__(self):
        self.mastery = 0  # 0: Low, 1: Medium, 2: High
        self.streak = 0   # Number of consecutive correct answers
        self.history = [] # To track performance over time

    def update_state(self, is_correct, difficulty_level):
        """
        Logic to update the student's internal state.
        difficulty_level: 0 (Easy), 1 (Medium), 2 (Hard)
        """
        if is_correct:
            self.streak += 1
            # Logic: If they get 2 hard/medium questions right in a row, increase mastery
            if self.streak >= 2 and difficulty_level >= self.mastery:
                self.mastery = min(self.mastery + 1, 2)
        else:
            self.streak = 0
            # Logic: If they fail an easy question, drop mastery
            if difficulty_level <= self.mastery:
                self.mastery = max(self.mastery - 1, 0)
        
        self.history.append(is_correct)

    def get_current_state(self):
        # State is a tuple of (Mastery, Streak)
        # We cap streak at 3 for the RL state space to keep it small
        return (self.mastery, min(self.streak, 3))