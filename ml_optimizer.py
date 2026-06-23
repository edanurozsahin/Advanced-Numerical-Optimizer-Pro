from flask import Flask, render_template, request, jsonify
import time
import math

app = Flask(__name__)

# --- 1. Akademik Hedef Fonksiyonları ---
def cost_function(x, y, func_type='bowl'):
    if func_type == 'rosenbrock':
        # Optimizasyonun en zorlu testi: Rosenbrock (Muz) Fonksiyonu
        return (1 - x)**2 + 100 * (y - x**2)**2
    elif func_type == 'saddle':
        # Eyer noktası (Algoritmaları şaşırtan tepe)
        return x**2 - y**2
    else:
        # Klasik Kase
        return (x**2) + (y**2)

# --- 2. Sayısal Türev Hesaplayıcı ---
def numerical_gradient(x, y, h, method='central', func_type='bowl'):
    try:
        if method == 'forward':
            grad_x = (cost_function(x + h, y, func_type) - cost_function(x, y, func_type)) / h
            grad_y = (cost_function(x, y + h, func_type) - cost_function(x, y, func_type)) / h
        elif method == 'backward':
            grad_x = (cost_function(x, y, func_type) - cost_function(x - h, y, func_type)) / h
            grad_y = (cost_function(x, y, func_type) - cost_function(x, y - h, func_type)) / h
        else: 
            grad_x = (cost_function(x + h, y, func_type) - cost_function(x - h, y, func_type)) / (2 * h)
            grad_y = (cost_function(x, y + h, func_type) - cost_function(x, y - h, func_type)) / (2 * h)
        return grad_x, grad_y
    except Exception as e:
        return 0, 0

# --- 3. Gelişmiş Optimizasyon Algoritması ---
def gradient_descent(start_x, start_y, learning_rate, h, method, max_iter, func_type, tolerance, adaptive):
    path = []
    current_x = start_x
    current_y = start_y
    current_lr = learning_rate
    
    stop_reason = "Max Iterations Reached"

    for i in range(max_iter):
        current_cost = cost_function(current_x, current_y, func_type)
        path.append({
            "step": i + 1,
            "x": round(current_x, 4),
            "y": round(current_y, 4),
            "z": round(current_cost, 4)
        })
        
        grad_x, grad_y = numerical_gradient(current_x, current_y, h, method, func_type)
        
        # Erken Durdurma Kriteri (Gradyan Vektörünün Büyüklüğü)
        grad_magnitude = math.sqrt(grad_x**2 + grad_y**2)
        if grad_magnitude < tolerance:
            stop_reason = f"Converged at Tolerance < {tolerance}"
            break
            
        # Dinamik Öğrenme Oranı (Çukura yaklaştıkça yavaşla)
        if adaptive:
            current_lr = learning_rate / (1 + 0.1 * i)
            
        current_x = current_x - (current_lr * grad_x)
        current_y = current_y - (current_lr * grad_y)
        
    return path, stop_reason

# --- 4. Web API ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/optimize', methods=['POST'])
def optimize():
    data = request.json
    start_x = float(data.get('start_x', 2.0))
    start_y = float(data.get('start_y', 2.0))
    learning_rate = float(data.get('learning_rate', 0.1))
    h = float(data.get('h', 0.01))
    method = data.get('method', 'central')
    max_iter = int(data.get('max_iter', 100))
    func_type = data.get('func_type', 'bowl')
    tolerance = float(data.get('tolerance', 0.001))
    adaptive = data.get('adaptive', False)
    
    start_time = time.perf_counter()
    optimization_path, stop_reason = gradient_descent(start_x, start_y, learning_rate, h, method, max_iter, func_type, tolerance, adaptive)
    end_time = time.perf_counter()
    
    execution_time_ms = round((end_time - start_time) * 1000, 4)
    
    return jsonify({
        "path": optimization_path,
        "execution_time_ms": execution_time_ms,
        "stop_reason": stop_reason
    })

if __name__ == '__main__':
    app.run(debug=True)