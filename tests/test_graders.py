from delivery_env.graders.easy import grade_easy
from delivery_env.graders.medium import grade_medium
from delivery_env.graders.hard import grade_hard

def make_state(n: int, spread: float = 5.0) -> dict:
   return {
       "n_entities": n,
       "task_name": "easy" if n == 5 else "hard",
       "orders": [{"x": i * spread, "y": 0.0} for i in range(n)],
       "shops": [{"x": i * spread + 0.2, "y": 0.2} for i in range(n)],
       "riders": [{"x": i * spread + 0.1, "y": 0.1} for i in range(n)],
   }

def make_action(n: int) -> dict:
   return {
       "assignments": [
           {
               "rider_id": f"rider_{chr(65+i)}",
               "shop_ids": [f"shop_{i+1}"],
               "order_ids": [f"order_{i+1}"],
               "route": [f"shop_{i+1}", f"order_{i+1}"]
           }
           for i in range(n)
       ],
       "rationale": "test"
   }

def make_bad_action(n: int) -> dict:
   return {"assignments": [], "rationale": "empty"}

def test_easy_score_range():
   state = make_state(5)
   good = grade_easy(make_action(5), state)
   bad = grade_easy(make_bad_action(5), state)
   assert 0.0 <= bad <= 1.0
   assert 0.0 <= good <= 1.0
   assert good != bad, "Grader must return different scores for different inputs"

def test_medium_score_range():
   state = make_state(10)
   good = grade_medium(make_action(10), state)
   bad = grade_medium(make_bad_action(10), state)
   assert 0.0 <= bad <= 1.0
   assert 0.0 <= good <= 1.0
   assert good != bad

def test_hard_score_range():
   state = make_state(10)
   good = grade_hard(make_action(10), state)
   bad = grade_hard(make_bad_action(10), state)
   assert 0.0 <= bad <= 1.0
   assert 0.0 <= good <= 1.0
   assert good != bad

def test_graders_deterministic():
   state = make_state(5)
   action = make_action(5)
   score1 = grade_easy(action, state)
   score2 = grade_easy(action, state)
   assert score1 == score2
