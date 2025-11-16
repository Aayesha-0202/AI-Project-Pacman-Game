from flask import Flask, render_template, jsonify
from flask_cors import CORS
import time
import random
import copy
import math
from collections import deque
import threading

app = Flask(__name__)
CORS(app)

# Store experiment results
experiment_results = {
    "status": "idle",
    "progress": 0,
    "results": None
}

################################################################################
# GAME ENVIRONMENT (Same as your code)
################################################################################

def manhattan_distance(pos1, pos2):
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

class GameState:
    def __init__(self, layout_text):
        self.layout_text = layout_text
        self.layout_text = [line.rstrip() for line in layout_text]
        max_width = max(len(line) for line in self.layout_text) if self.layout_text else 0
        self.layout_text = [line.ljust(max_width) for line in self.layout_text]
        
        self.width = len(self.layout_text[0]) if self.layout_text else 0
        self.height = len(self.layout_text)
        self.walls = [[False for _ in range(self.width)] for _ in range(self.height)]
        self.food = [[False for _ in range(self.width)] for _ in range(self.height)]
        self.power_pellets = [[False for _ in range(self.width)] for _ in range(self.height)]
        self.agent_positions = []
        self.num_food = 0
        self.score = 0
        self.game_over = False
        self.win = False
        self.power_mode = False
        self.power_timer = 0

        for y, line in enumerate(self.layout_text):
            for x, char in enumerate(line):
                if char == '%':
                    self.walls[y][x] = True
                elif char == '.':
                    self.food[y][x] = True
                    self.num_food += 1
                elif char == 'o':
                    self.power_pellets[y][x] = True
                    self.num_food += 1
                elif char == 'P':
                    self.agent_positions.append(('P', (x, y)))
                elif char == 'G':
                    self.agent_positions.append(('G', (x, y)))

    def get_num_agents(self):
        return len(self.agent_positions)

    def is_win(self):
        return self.num_food == 0

    def is_lose(self):
        pacman_pos = self.get_pacman_position()
        ghost_positions = self.get_ghost_positions()
        return pacman_pos in ghost_positions and not self.power_mode

    def get_score(self):
        return self.score

    def get_pacman_position(self):
        for agent_type, pos in self.agent_positions:
            if agent_type == 'P':
                return pos
        return None

    def get_ghost_positions(self):
        return [pos for agent_type, pos in self.agent_positions if agent_type == 'G']

    def get_food(self):
        return self.food

    def get_legal_actions(self, agent_index):
        if self.is_win() or self.is_lose():
            return []

        x, y = self.agent_positions[agent_index][1]
        actions = []
        for dx, dy, action in [(-1, 0, 'West'), (1, 0, 'East'), (0, -1, 'North'), (0, 1, 'South')]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height and not self.walls[ny][nx]:
                actions.append(action)
        actions.append('Stop')
        return actions

    def generate_successor(self, agent_index, action):
        successor = copy.deepcopy(self)
        successor.score -= 1

        agent_type, (x, y) = self.agent_positions[agent_index]
        
        if action == 'North': y -= 1
        if action == 'South': y += 1
        if action == 'East':  x += 1
        if action == 'West':  x -= 1
        
        new_pos = (x, y)
        successor.agent_positions[agent_index] = (agent_type, new_pos)

        if agent_type == 'P':
            if successor.food[new_pos[1]][new_pos[0]]:
                successor.food[new_pos[1]][new_pos[0]] = False
                successor.num_food -= 1
                successor.score += 10
            
            if successor.power_pellets[new_pos[1]][new_pos[0]]:
                successor.power_pellets[new_pos[1]][new_pos[0]] = False
                successor.num_food -= 1
                successor.power_mode = True
                successor.power_timer = 8
                successor.score += 50

            if successor.is_lose():
                successor.score -= 500
            if successor.is_win():
                successor.score += 500
        
        if successor.power_mode:
            successor.power_timer -= 1
            if successor.power_timer == 0:
                successor.power_mode = False

        return successor

################################################################################
# AGENTS (Same as your code)
################################################################################

class Agent:
    def __init__(self, time_budget=0.1):
        self.time_budget = time_budget
        self.nodes_expanded = 0
        self.search_depth = 0
        self.move_time = 0

    def get_action(self, game_state):
        raise NotImplementedError

class RandomAgent(Agent):
    def get_action(self, game_state):
        start_time = time.time()
        legal_actions = game_state.get_legal_actions(0)
        self.move_time = time.time() - start_time
        return random.choice(legal_actions) if legal_actions else 'Stop'

class MinimaxAgent(Agent):
    def __init__(self, time_budget=0.1, use_alpha_beta=False, evaluation_function=None, max_depth=3):
        super().__init__(time_budget)
        self.use_alpha_beta = use_alpha_beta
        self.evaluation_function = evaluation_function if evaluation_function else self.default_eval_func
        self.max_depth = max_depth

    def get_action(self, game_state):
        start_time = time.time()
        self.nodes_expanded = 0
        best_action = 'Stop'
        
        for depth in range(1, self.max_depth + 1):
            if time.time() - start_time >= self.time_budget:
                break
            self.search_depth = depth
            action, _ = self.minimax_decision(game_state, depth)
            if action:
                best_action = action
        
        self.move_time = time.time() - start_time
        return best_action

    def minimax_decision(self, game_state, depth):
        self.nodes_expanded += 1
        actions = game_state.get_legal_actions(0)
        if not actions:
            return 'Stop', 0

        best_action = None
        if self.use_alpha_beta:
            alpha = -float('inf')
            beta = float('inf')
            max_val = -float('inf')
            for action in actions:
                successor = game_state.generate_successor(0, action)
                val = self.min_value(successor, 1, depth, alpha, beta)
                if val > max_val:
                    max_val = val
                    best_action = action
                alpha = max(alpha, max_val)
        else:
            max_val = -float('inf')
            for action in actions:
                successor = game_state.generate_successor(0, action)
                val = self.min_value(successor, 1, depth, None, None)
                if val > max_val:
                    max_val = val
                    best_action = action
        
        return best_action, max_val

    def max_value(self, game_state, agent_index, depth, alpha, beta):
        self.nodes_expanded += 1
        if depth == 0 or game_state.is_win() or game_state.is_lose():
            return self.evaluation_function(game_state)

        v = -float('inf')
        for action in game_state.get_legal_actions(agent_index):
            successor = game_state.generate_successor(agent_index, action)
            v = max(v, self.min_value(successor, agent_index + 1, depth, alpha, beta))
            if self.use_alpha_beta and v > beta:
                return v
            if self.use_alpha_beta:
                alpha = max(alpha, v)
        return v

    def min_value(self, game_state, agent_index, depth, alpha, beta):
        self.nodes_expanded += 1
        if depth == 0 or game_state.is_win() or game_state.is_lose():
            return self.evaluation_function(game_state)
        
        v = float('inf')
        num_agents = game_state.get_num_agents()
        
        for action in game_state.get_legal_actions(agent_index):
            successor = game_state.generate_successor(agent_index, action)
            if agent_index == num_agents - 1:
                v = min(v, self.max_value(successor, 0, depth - 1, alpha, beta))
            else:
                v = min(v, self.min_value(successor, agent_index + 1, depth, alpha, beta))

            if self.use_alpha_beta and v < alpha:
                return v
            if self.use_alpha_beta:
                beta = min(beta, v)
        return v

    def is_trapped(self, game_state, pos):
        x, y = pos
        reachable_count = 0
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < game_state.width and 0 <= ny < game_state.height:
                if not game_state.walls[ny][nx]:
                    reachable_count += 1
        return reachable_count <= 1

    def default_eval_func(self, game_state):
        if game_state.is_win(): return float('inf')
        if game_state.is_lose(): return -float('inf')

        pacman_pos = game_state.get_pacman_position()
        ghost_positions = game_state.get_ghost_positions()
        food_grid = game_state.get_food()
        power_grid = game_state.power_pellets

        score = game_state.get_score()

        food_positions = [(x, y) for y, row in enumerate(food_grid) for x, has_food in enumerate(row) if has_food]
        if food_positions:
            nearest_food_dist = min(manhattan_distance(pacman_pos, pos) for pos in food_positions)
            score -= 1.5 * nearest_food_dist
        
        score -= 4 * game_state.num_food

        power_positions = [(x, y) for y, row in enumerate(power_grid) for x, has_power in enumerate(row) if has_power]
        if power_positions and not game_state.power_mode:
            nearest_power_dist = min(manhattan_distance(pacman_pos, pos) for pos in power_positions)
            score += 5 / (1 + nearest_power_dist)

        if game_state.power_mode:
            score += 20 * game_state.power_timer
            nearest_ghost_dist = min(manhattan_distance(pacman_pos, g_pos) for g_pos in ghost_positions)
            score -= nearest_ghost_dist

        if not game_state.power_mode and ghost_positions:
            min_ghost_dist = min(manhattan_distance(pacman_pos, g_pos) for g_pos in ghost_positions)
            if min_ghost_dist < 2:
                return -float('inf')
            score -= 2 * (1.0 / min_ghost_dist)

        if self.is_trapped(game_state, pacman_pos):
            score -= 10

        return score

class DeterministicGhost(Agent):
    def get_action(self, game_state, agent_index):
        pacman_pos = game_state.get_pacman_position()
        legal_actions = game_state.get_legal_actions(agent_index)
        
        best_action = 'Stop'
        min_dist = float('inf')

        for action in legal_actions:
            successor = game_state.generate_successor(agent_index, action)
            ghost_pos = successor.agent_positions[agent_index][1]
            dist = manhattan_distance(pacman_pos, ghost_pos)
            if dist < min_dist:
                min_dist = dist
                best_action = action
        return best_action

################################################################################
# EXPERIMENT ENGINE
################################################################################

def run_game(layout, pacman_agent, max_turns=100):
    game_state = GameState(layout)
    ghost_agent = DeterministicGhost()
    num_agents = game_state.get_num_agents()
    
    total_search_depth = 0
    total_nodes_expanded = 0
    total_move_time = 0
    moves = 0

    for turn in range(max_turns):
        if game_state.is_win() or game_state.is_lose():
            break

        pacman_action = pacman_agent.get_action(copy.deepcopy(game_state))
        game_state = game_state.generate_successor(0, pacman_action)
        
        total_search_depth += pacman_agent.search_depth
        total_nodes_expanded += pacman_agent.nodes_expanded
        total_move_time += pacman_agent.move_time
        moves += 1

        for i in range(1, num_agents):
            if game_state.is_win() or game_state.is_lose(): break
            ghost_action = ghost_agent.get_action(game_state, i)
            game_state = game_state.generate_successor(i, ghost_action)
    
    avg_depth = total_search_depth / moves if moves > 0 else 0
    avg_nodes = total_nodes_expanded / moves if moves > 0 else 0
    avg_time = total_move_time / moves if moves > 0 else 0
    nodes_per_sec = total_nodes_expanded / total_move_time if total_move_time > 0 else 0

    return {
        "win": game_state.is_win(),
        "score": game_state.get_score(),
        "avg_depth": avg_depth,
        "avg_nodes": avg_nodes,
        "nodes_per_sec": nodes_per_sec
    }

def run_experiments_thread():
    global experiment_results
    
    experiment_results["status"] = "running"
    experiment_results["progress"] = 0
    
    small_layout = [
        "%%%%%%%%%%%%%%%%%%%",
        "%P.....o........G.%",
        "%..................%",
        "%%%%%%%%%%%%%%%%%%%"
    ]

    time_budgets_ms = [50, 100, 200]
    num_trials = 5

    agents_to_test = {
        "Random": lambda budget: RandomAgent(),
        "Minimax": lambda budget: MinimaxAgent(time_budget=budget/1000, use_alpha_beta=False, max_depth=8),
        "Minimax+AlphaBeta": lambda budget: MinimaxAgent(time_budget=budget/1000, use_alpha_beta=True, max_depth=8)
    }
    
    results = {}
    total_tests = len(agents_to_test) * len(time_budgets_ms) * num_trials
    completed_tests = 0

    for name, agent_builder in agents_to_test.items():
        if name == "Random":
            budgets = [0]
        else:
            budgets = time_budgets_ms
        
        for budget in budgets:
            key = f"{name} ({budget}ms)" if budget > 0 else name
            
            trial_results = {
                "wins": 0, "scores": [], "depths": [], "nodes": [], "nps": []
            }

            for i in range(num_trials):
                agent = agent_builder(budget)
                result = run_game(small_layout, agent)
                if result["win"]:
                    trial_results["wins"] += 1
                trial_results["scores"].append(result["score"])
                trial_results["depths"].append(result["avg_depth"])
                trial_results["nodes"].append(result["avg_nodes"])
                trial_results["nps"].append(result["nodes_per_sec"])
                
                completed_tests += 1
                experiment_results["progress"] = int((completed_tests / total_tests) * 100)
            
            results[key] = {
                "Win Rate (%)": (trial_results["wins"] / num_trials) * 100,
                "Avg. Score": sum(trial_results["scores"]) / num_trials,
                "Avg. Search Depth": sum(trial_results["depths"]) / num_trials if name != "Random" else 0,
                "Nodes/Sec": sum(trial_results["nps"]) / num_trials if name != "Random" else 0,
                "Avg. Nodes Expanded": sum(trial_results["nodes"]) / num_trials if name != "Random" else 0
            }

    # Calculate pruning effectiveness
    pruning_data = []
    for budget in time_budgets_ms:
        minimax_key = f"Minimax ({budget}ms)"
        ab_key = f"Minimax+AlphaBeta ({budget}ms)"
        if minimax_key in results and ab_key in results:
            nodes_mm = results[minimax_key]["Avg. Nodes Expanded"]
            nodes_ab = results[ab_key]["Avg. Nodes Expanded"]
            if nodes_mm > 0:
                reduction = 100 * (1 - (nodes_ab / nodes_mm))
                pruning_data.append({
                    "budget": budget,
                    "minimax_nodes": nodes_mm,
                    "ab_nodes": nodes_ab,
                    "reduction": reduction
                })

    experiment_results["status"] = "complete"
    experiment_results["progress"] = 100
    experiment_results["results"] = {
        "main_results": results,
        "pruning_effectiveness": pruning_data
    }

################################################################################
# FLASK ROUTES
################################################################################

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/start_experiments', methods=['POST'])
def start_experiments():
    global experiment_results
    if experiment_results["status"] == "running":
        return jsonify({"error": "Experiments already running"}), 400
    
    thread = threading.Thread(target=run_experiments_thread)
    thread.daemon = True
    thread.start()
    
    return jsonify({"message": "Experiments started"})

@app.route('/api/experiment_status')
def get_experiment_status():
    return jsonify(experiment_results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
