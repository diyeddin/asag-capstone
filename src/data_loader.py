import re
import glob
import pandas as pd
from typing import Dict, List

class MohlerDataLoader:
    """
    Handles loading and restructuring the Mohler dataset from its raw file format.
    """
    def __init__(self, data_path: str, scores_path: str, questions_file: str, answers_file: str):
        self.data_path = data_path
        self.scores_path = scores_path
        self.questions_file = questions_file
        self.answers_file = answers_file
        self.questions = self._load_key_value_file(self.questions_file)
        self.answers = self._load_key_value_file(self.answers_file)

    def _load_key_value_file(self, filepath: str) -> Dict[str, str]:
        """Loads files with 'id text' format into a dictionary."""
        data_dict = {}
        with open(filepath) as file:
            for line in file:
                match = re.match(r"^(\d+\.\d+)\s+(.*)$", line)
                if match:
                    data_dict[match.group(1)] = match.group(2)
        return data_dict

    def _load_student_data(self) -> Dict:
        """Loads and parses all student answer and score files."""
        students = {}
        # Load student answers
        for f in sorted(glob.glob(f"{self.data_path}/*"))[:-3]: # Exclude questions, answers, readme
            student_id = os.path.basename(f)
            students[student_id] = {}
            with open(f, 'r', encoding='latin-1') as file:
                for line in file:
                    match = re.match(r"^(\d+\.\d+)\s+(.*)$", line)
                    if match:
                        number, text = match.group(1), match.group(2)
                        students[student_id][number] = {'answer': text}

        # Load scores and merge them
        for f in sorted(glob.glob(f'{self.scores_path}/*')):
            question_id = os.path.basename(f)
            with open(f + '/ave', 'r') as file:
                for student_id, line in zip(sorted(students.keys()), file):
                    if question_id in students[student_id]:
                        students[student_id][question_id]['score'] = float(line.strip())
        return students

    def get_structured_dataframe(self) -> pd.DataFrame:
        """Orchestrates loading and returns a single structured pandas DataFrame."""
        students_data = self._load_student_data()
        restructured_data = []
        for student_id, student_answers in students_data.items():
            for question_id, details in student_answers.items():
                if question_id in self.answers and 'score' in details:
                    restructured_data.append({
                        'reference_answer': self.answers[question_id],
                        'student_answer': details['answer'],
                        'score': details['score']
                    })
        return pd.DataFrame(restructured_data)