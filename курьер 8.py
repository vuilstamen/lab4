import os
import sys
import gc
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import heapq

def get_int_input(prompt):
    """Безопасный ввод целого числа от пользователя."""
    while True:
        try:
            val = int(input(prompt))
            if val < 0:
                print("Значение должно быть больше или равно 0.")
                continue
            return val
        except ValueError:
            print("Пожалуйста, введите корректное целое число.")

def check_memory(required_mb=100):
    """Резервная система отключения: проверяет доступность памяти."""
    try:
        arr = bytearray(1024 * 1024 * required_mb)
        del arr
        return True
    except MemoryError:
        return False

def create_grid(width, height, n_1x1, n_5x1, n_3x4):
    """Создает карту и размещает на ней дома с учетом отступов."""
    grid = np.zeros((height, width), dtype=int)
    
    buildings = []
    for _ in range(n_1x1): buildings.append((1, 1))
    for _ in range(n_5x1): buildings.append((5, 1))
    for _ in range(n_3x4): buildings.append((3, 4))
    
    random.shuffle(buildings)
    
    for bw, bh in buildings:
        if random.random() < 0.5:
            bw, bh = bh, bw
            
        placed = False
        for _ in range(1000):
            r = random.randint(0, height - bh)
            c = random.randint(0, width - bw)
            
            covers_start = (r <= 0 <= r + bh - 1) and (c <= 0 <= c + bw - 1)
            covers_end = (r <= height - 1 <= r + bh - 1) and (c <= width - 1 <= c + bw - 1)
            if covers_start or covers_end:
                continue
                
            r1, r2 = max(0, r - 1), min(height, r + bh + 1)
            c1, c2 = max(0, c - 1), min(width, c + bw + 1)
            
            if np.sum(grid[r1:r2, c1:c2]) == 0:
                grid[r:r+bh, c:c+bw] = 1
                placed = True
                # Вывод оставшихся свободных клеток удален по требованию
                break
                
        if not placed:
            return None
            
    return grid

def create_weights_and_display(grid, n_yellow=0, n_red=0, n_orange=0):
    """
    Создает матрицу весов и цветную матрицу для отображения.
    Размещает желтые, красные и оранжевые зоны без пересечений.
    """
    height, width = grid.shape
    weights = np.ones_like(grid, dtype=int)
    display_grid = np.ones((height, width, 3))
    display_grid[grid == 1] = [0, 0, 0] # Здания черные
    
    # Конфигурация зон: (количество, вес, ширина, высота, цвет, имя)
    zones_info = [
        (n_yellow, 3, 3, 1, [1.0, 1.0, 0.0], "желтых 3х1"),
        (n_red, 7, 1, 1, [1.0, 0.0, 0.0], "красных 1х1"),
        (n_orange, 5, 2, 1, [1.0, 0.5, 0.0], "оранжевых 2х1")
    ]
    
    for n_zones, zone_weight, w_max, h_max, color, zone_name in zones_info:
        placed_zones = 0
        for i in range(n_zones):
            placed_this_zone = False
            for _ in range(1000):
                # Случайное вращение (если зона не квадратная)
                if w_max != h_max and random.random() < 0.5:
                    w, h = h_max, w_max
                else:
                    w, h = w_max, h_max
                    
                r = random.randint(0, height - h)
                c = random.randint(0, width - w)
                
                covers_start = (r <= 0 <= r + h - 1) and (c <= 0 <= c + w - 1)
                covers_end = (r <= height - 1 <= r + h - 1) and (c <= width - 1 <= c + w - 1)
                if covers_start or covers_end: continue
                
                # Строго проверяем, что клетки свободны от зданий (grid==0) и от других зон (weights==1)
                if np.all(grid[r:r+h, c:c+w] == 0) and np.all(weights[r:r+h, c:c+w] == 1):
                    weights[r:r+h, c:c+w] = zone_weight
                    display_grid[r:r+h, c:c+w] = color
                    placed_zones += 1
                    placed_this_zone = True
                    
                    # Вывод оставшихся свободных клеток
                    free_cells = np.sum((grid == 0) & (weights == 1))
                    print(f"Размещена зона {zone_name}. Свободно клеток: {free_cells}")
                    break
                    
            if not placed_this_zone:
                print(f"Ошибка: невозможно разместить все {zone_name} области на незанятых участках. Успешно размещено: {placed_zones} из {n_zones}.")
                break # Прерываем попытки разместить этот тип зон, переходим к следующему
                
    return weights, display_grid

# --- Алгоритмы поиска пути ---

def bfs(grid, start, end):
    queue = deque([start])
    visited = {start}
    parent = {start: None}
    explored = []
    while queue:
        curr = queue.popleft()
        explored.append(curr)
        if curr == end: break
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = curr[0] + dr, curr[1] + dc
            if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] == 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                parent[(nr, nc)] = curr
                queue.append((nr, nc))
    return reconstruct_path(parent, end), explored

def dfs(grid, start, end):
    stack = [start]
    visited = {start}
    parent = {start: None}
    explored = []
    while stack:
        curr = stack.pop()
        explored.append(curr)
        if curr == end: break
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = curr[0] + dr, curr[1] + dc
            if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] == 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                parent[(nr, nc)] = curr
                stack.append((nr, nc))
    return reconstruct_path(parent, end), explored

def dijkstra(grid, weights, start, end):
    """Алгоритм Дейкстры, учитывающий веса клеток."""
    pq = [(weights[start], start)]
    dist = {start: weights[start]}
    parent = {start: None}
    visited = set()
    explored = []
    while pq:
        d, curr = heapq.heappop(pq)
        if curr in visited: continue
        visited.add(curr)
        explored.append(curr)
        if curr == end: break
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = curr[0] + dr, curr[1] + dc
            if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] == 0:
                nd = d + weights[nr, nc]
                if nd < dist.get((nr, nc), float('inf')):
                    dist[(nr, nc)] = nd
                    parent[(nr, nc)] = curr
                    heapq.heappush(pq, (nd, (nr, nc)))
    return reconstruct_path(parent, end), explored

def reconstruct_path(parent, end):
    path = []
    curr = end
    while curr is not None:
        path.append(curr)
        curr = parent.get(curr)
    return path[::-1] if path and path[-1] == (0, 0) else []

# --- Отрисовка и сохранение ---

def apply_graph_paper_style(ax, width, height):
    """Применяет стиль 'тетрадного листа' — добавляет сетку."""
    ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)
    ax.tick_params(which='both', length=0)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)

def draw_final_map(display_grid, paths, folder):
    """Рисует и сохраняет итоговую карту со всеми путями."""
    height, width = display_grid.shape[:2]
    fig, ax = plt.subplots(figsize=(10, 10))
    
    ax.imshow(display_grid)
    
    colors = ['red', 'green', 'blue']
    labels = ['BFS', 'DFS', 'Dekstra']
    
    # Смещения (offsets) формируют треугольник, чтобы линии не налезали друг на друга
    offsets = [(-0.2, -0.2), (0.2, -0.2), (0.0, 0.2)]
    
    for i, path in enumerate(paths):
        if not path: continue
        r = [p[0] for p in path]
        c = [p[1] for p in path]
        
        dr, dc = offsets[i]
        r_offset = [val + dr for val in r]
        c_offset = [val + dc for val in c]
        
        ax.plot(c_offset, r_offset, color=colors[i], linewidth=1.5, label=labels[i])
        
    # Разные цвета для старта и финиша
    ax.plot(0, 0, 'c*', markersize=15, label='Старт') 
    ax.plot(width - 1, height - 1, 'm*', markersize=15, label='Финиш')
    
    # Заголовок удален по требованию
    # Легенда выведена сбоку, чтобы не перекрывать поле
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
    
    apply_graph_paper_style(ax, width, height)
    
    # bbox_inches='tight' гарантирует, что легенда сбоку не будет обрезана при сохранении
    fig.savefig(os.path.join(folder, "final_map.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

# --- Главная функция ---

def main():
    print("=== Настройка карты города ===")
    width = get_int_input("Введите ширину поля: ")
    height = get_int_input("Введите высоту поля: ")
    
    print("\n=== Количество зданий ===")
    n_1x1 = get_int_input("Частные дома (1x1): ")
    n_5x1 = get_int_input("Пятиэтажки (5x1): ")
    n_3x4 = get_int_input("Торговые центры (3x4): ")
    
    print("\nГенерация карты...")
    grid = create_grid(width, height, n_1x1, n_5x1, n_3x4)
    
    if grid is None:
        print("ошибка, невозможно разместить дома")
        return
        
    print("Карта успешно сгенерирована.")
    
    print("\n=== Настройка весов ===")
    choice = get_int_input("Все клетки поля равновесные? (1 - да, 2 - нет): ")
    
    if choice == 1:
        weights, display_grid = create_weights_and_display(grid)
    else:
        n_yellow = get_int_input("Введите количество желтых участков 3х1 (вес 3): ")
        n_red = get_int_input("Введите количество красных участков 1х1 (вес 7): ")
        n_orange = get_int_input("Введите количество оранжевых участков 2х1 (вес 5): ")
        weights, display_grid = create_weights_and_display(grid, n_yellow, n_red, n_orange)
        
    if not check_memory(required_mb=150):
        print("Ошибка: Недостаточно оперативной памяти для визуализации карты. Программа остановлена.")
        sys.exit(1)
        
    output_dir = "couriers_output"
    os.makedirs(output_dir, exist_ok=True)
    
    start = (0, 0)
    end = (height - 1, width - 1)
    
    print("\nПоиск маршрутов курьеров...")
    path_bfs, _ = bfs(grid, start, end)
    path_dfs, _ = dfs(grid, start, end)
    path_dij, _ = dijkstra(grid, weights, start, end)
    
    paths = [path_bfs, path_dfs, path_dij]
    names = ['(BFS)', '(DFS)', '(Dekstra)']
    
    print("\n=== Результаты ===")
    for i, path in enumerate(paths):
        if path:
            steps = len(path) - 1
            path_weight = sum(weights[r, c] for r, c in path)
            print(f"{names[i]}: прошел {steps} шагов, вес пути = {path_weight}.")
        else:
            print(f"{names[i]}: не смог найти путь до цели.")
            
    print("\nОтрисовка и сохранение изображения...")
    
    try:
        draw_final_map(display_grid, paths, output_dir)
        print(f"\nГотово! Итоговая карта сохранена в папку '{output_dir}' под именем 'final_map.png'.")
        gc.collect()
        
    except MemoryError:
        print("\nКритическая ошибка: Закончилась оперативная память во время отрисовки изображения.")
        sys.exit(1)
    except Exception as e:
        print(f"\nПроизошла ошибка при сохранении: {e}")

if __name__ == "__main__":
    main()