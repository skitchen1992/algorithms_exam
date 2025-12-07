from collections import defaultdict
from heapq import heappush, heappop
from typing import Dict, List, Tuple, Optional, Set
from enum import Enum


class Criterion(Enum):
    """Перечисление критериев оптимизации маршрута."""

    LENGTH = "Д"  # Длина
    TIME = "В"  # Время
    COST = "С"  # Стоимость


class Road:
    """Класс для представления дороги между двумя городами."""

    def __init__(self, city1_id: int, city2_id: int, length: int, time: int, cost: int):
        """
        Инициализация дороги.

        Args:
            city1_id: ID первого города
            city2_id: ID второго города
            length: Длина дороги в километрах
            time: Время проезда в минутах
            cost: Стоимость проезда в рублях
        """
        self.city1_id = city1_id
        self.city2_id = city2_id
        self.length = length
        self.time = time
        self.cost = cost

    def get_value(self, criterion: Criterion) -> int:
        """
        Получить значение дороги по указанному критерию.

        Args:
            criterion: Критерий оптимизации

        Returns:
            Значение дороги по критерию
        """
        if criterion == Criterion.LENGTH:
            return self.length
        elif criterion == Criterion.TIME:
            return self.time
        elif criterion == Criterion.COST:
            return self.cost


class Route:
    """Класс для представления маршрута между городами."""

    def __init__(self, path: List[str], length: int, time: int, cost: int):
        """
        Инициализация маршрута.

        Args:
            path: Список названий городов в порядке следования
            length: Общая длина маршрута
            time: Общее время маршрута
            cost: Общая стоимость маршрута
        """
        self.path = path
        self.length = length
        self.time = time
        self.cost = cost

    def get_value(self, criterion: Criterion) -> int:
        """
        Получить значение маршрута по указанному критерию.

        Args:
            criterion: Критерий оптимизации

        Returns:
            Значение маршрута по критерию
        """
        if criterion == Criterion.LENGTH:
            return self.length
        elif criterion == Criterion.TIME:
            return self.time
        elif criterion == Criterion.COST:
            return self.cost


class RouteOptimizer:
    """Основной класс для оптимизации маршрутов."""

    def __init__(self):
        # Словарь: ID города -> название города
        self.cities: Dict[int, str] = {}
        # Словарь: название города -> ID города
        self.city_name_to_id: Dict[str, int] = {}
        # Граф: ID города -> список дорог
        self.graph: Dict[int, List[Road]] = defaultdict(list)

    def add_city(self, city_id: int, city_name: str):
        """
        Добавить город в систему.

        Args:
            city_id: ID города
            city_name: Название города
        """
        self.cities[city_id] = city_name
        self.city_name_to_id[city_name] = city_id

    def add_road(self, city1_id: int, city2_id: int, length: int, time: int, cost: int):
        """
        Добавить дорогу в граф.

        Args:
            city1_id: ID первого города
            city2_id: ID второго города
            length: Длина дороги
            time: Время проезда
            cost: Стоимость проезда
        """
        road = Road(city1_id, city2_id, length, time, cost)
        # Дороги двусторонние, добавляем в обе стороны
        self.graph[city1_id].append(road)
        self.graph[city2_id].append(Road(city2_id, city1_id, length, time, cost))

    def dijkstra(
        self, start_id: int, end_id: int, criterion: Criterion
    ) -> Optional[Route]:
        """
        Найти оптимальный маршрут между двумя городами по указанному критерию
        с использованием алгоритма Дейкстры.

        Args:
            start_id: ID города отправления
            end_id: ID города назначения
            criterion: Критерий оптимизации

        Returns:
            Оптимальный маршрут или None, если маршрут не найден
        """
        # Расстояния от начальной точки до каждой вершины
        distances: Dict[int, int] = {start_id: 0}
        # Предшественники для восстановления пути
        predecessors: Dict[int, Optional[int]] = {start_id: None}
        # Очередь с приоритетом: (расстояние, ID города)
        priority_queue = [(0, start_id)]
        # Множество посещенных вершин
        visited: Set[int] = set()

        # Для хранения всех параметров пути (длина, время, стоимость)
        path_params: Dict[int, Tuple[int, int, int]] = {start_id: (0, 0, 0)}

        while priority_queue:
            current_dist, current_id = heappop(priority_queue)

            # Если уже обработали эту вершину, пропускаем
            if current_id in visited:
                continue

            visited.add(current_id)

            # Если достигли конечной точки
            if current_id == end_id:
                # Восстанавливаем путь
                path = []
                node = end_id
                while node is not None:
                    path.append(self.cities[node])
                    node = predecessors[node]
                path.reverse()

                # Получаем итоговые параметры маршрута
                length, time, cost = path_params[end_id]
                return Route(path, length, time, cost)

            # Обрабатываем соседей
            for road in self.graph[current_id]:
                # Определяем соседний город
                neighbor_id = (
                    road.city2_id if road.city1_id == current_id else road.city1_id
                )

                if neighbor_id in visited:
                    continue

                # Получаем значение по критерию оптимизации
                edge_value = road.get_value(criterion)
                new_dist = current_dist + edge_value

                # Обновляем расстояние, если нашли более короткий путь
                if neighbor_id not in distances or new_dist < distances[neighbor_id]:
                    distances[neighbor_id] = new_dist
                    predecessors[neighbor_id] = current_id

                    # Обновляем параметры пути
                    current_length, current_time, current_cost = path_params[current_id]
                    new_length = current_length + road.length
                    new_time = current_time + road.time
                    new_cost = current_cost + road.cost
                    path_params[neighbor_id] = (new_length, new_time, new_cost)

                    heappush(priority_queue, (new_dist, neighbor_id))

        return None

    def find_optimal_routes(
        self, start_city: str, end_city: str
    ) -> Dict[Criterion, Optional[Route]]:
        """
        Найти оптимальные маршруты по всем критериям.

        Args:
            start_city: Название города отправления
            end_city: Название города назначения

        Returns:
            Словарь оптимальных маршрутов по каждому критерию
        """
        start_id = self.city_name_to_id.get(start_city)
        end_id = self.city_name_to_id.get(end_city)

        if start_id is None or end_id is None:
            return {criterion: None for criterion in Criterion}

        routes = {}
        for criterion in Criterion:
            routes[criterion] = self.dijkstra(start_id, end_id, criterion)

        return routes

    def find_compromise_route(
        self, routes: Dict[Criterion, Optional[Route]], priorities: List[Criterion]
    ) -> Optional[Route]:
        """
        Найти компромиссный маршрут на основе приоритетов.

        Алгоритм: сравниваем все найденные оптимальные маршруты по приоритетам,
        последовательно применяя критерии от наиболее важного к наименее важному.

        Args:
            routes: Словарь оптимальных маршрутов по каждому критерию
            priorities: Список приоритетов критериев (от наиболее важного к наименее важному)

        Returns:
            Компромиссный маршрут или None
        """
        # Фильтруем существующие маршруты
        available_routes = {k: v for k, v in routes.items() if v is not None}

        if not available_routes:
            return None

        # Если есть только один маршрут, возвращаем его
        if len(available_routes) == 1:
            return list(available_routes.values())[0]

        # Получаем список всех уникальных маршрутов
        # (несколько критериев могут дать одинаковый маршрут)
        unique_routes = []
        seen_paths = set()
        for route in available_routes.values():
            path_tuple = tuple(route.path)
            if path_tuple not in seen_paths:
                seen_paths.add(path_tuple)
                unique_routes.append(route)

        # Если все маршруты одинаковые, возвращаем любой
        if len(unique_routes) == 1:
            return unique_routes[0]

        # Сравниваем все уникальные маршруты по приоритетам
        best_route = unique_routes[0]
        for route in unique_routes[1:]:
            best_route = self._compare_routes(best_route, route, priorities)

        return best_route

    def _compare_routes(
        self, route1: Route, route2: Route, priorities: List[Criterion]
    ) -> Route:
        """
        Сравнить два маршрута по приоритетам и вернуть лучший.

        Args:
            route1: Первый маршрут
            route2: Второй маршрут
            priorities: Список приоритетов критериев

        Returns:
            Лучший маршрут
        """
        for priority in priorities:
            val1 = route1.get_value(priority)
            val2 = route2.get_value(priority)
            if val1 < val2:
                return route1
            elif val2 < val1:
                return route2
        # Если все критерии равны, возвращаем первый
        return route1


def parse_input_file(
    filename: str,
) -> Tuple[RouteOptimizer, List[Tuple[str, str, List[Criterion]]]]:
    """
    Парсить входной файл и создать оптимизатор маршрутов.

    Args:
        filename: Путь к входному файлу

    Returns:
        Кортеж из оптимизатора маршрутов и списка запросов
    """
    optimizer = RouteOptimizer()
    requests = []

    current_section = None

    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Пропускаем пустые строки
            if not line:
                continue

            # Определяем секцию
            if line.startswith("[") and line.endswith("]"):
                current_section = line[1:-1]
                continue

            # Обрабатываем секцию CITIES
            if current_section == "CITIES":
                if ":" in line:
                    parts = line.split(":", 1)
                    city_id = int(parts[0].strip())
                    city_name = parts[1].strip()
                    optimizer.add_city(city_id, city_name)

            # Обрабатываем секцию ROADS
            elif current_section == "ROADS":
                if ":" in line:
                    # Формат: ID1 - ID2: длина, время, стоимость
                    parts = line.split(":", 1)
                    cities_part = parts[0].strip()
                    params_part = parts[1].strip()

                    # Парсим города
                    if " - " in cities_part:
                        city_ids = cities_part.split(" - ")
                        city1_id = int(city_ids[0].strip())
                        city2_id = int(city_ids[1].strip())

                        # Парсим параметры
                        params = [int(p.strip()) for p in params_part.split(",")]
                        length, time, cost = params[0], params[1], params[2]

                        optimizer.add_road(city1_id, city2_id, length, time, cost)

            # Обрабатываем секцию REQUESTS
            elif current_section == "REQUESTS":
                if "->" in line and "|" in line:
                    # Формат: Город_отправления -> Город_назначения | Приоритеты (Д,В,С)
                    parts = line.split("|")
                    route_part = parts[0].strip()
                    priorities_part = parts[1].strip()

                    # Парсим города
                    cities = route_part.split("->")
                    start_city = cities[0].strip()
                    end_city = cities[1].strip()

                    # Парсим приоритеты
                    priorities_str = priorities_part.strip()
                    # Убираем скобки
                    if priorities_str.startswith("(") and priorities_str.endswith(")"):
                        priorities_str = priorities_str[1:-1]

                    priority_chars = [p.strip() for p in priorities_str.split(",")]
                    priorities = []
                    for char in priority_chars:
                        if char == "Д":
                            priorities.append(Criterion.LENGTH)
                        elif char == "В":
                            priorities.append(Criterion.TIME)
                        elif char == "С":
                            priorities.append(Criterion.COST)

                    requests.append((start_city, end_city, priorities))

    return optimizer, requests


def format_route_output(criterion_name: str, route: Route) -> str:
    """
    Форматировать вывод маршрута для файла.

    Args:
        criterion_name: Название критерия (ДЛИНА, ВРЕМЯ, СТОИМОСТЬ)
        route: Маршрут для форматирования

    Returns:
        Отформатированная строка
    """
    path_str = " -> ".join(route.path)
    return f"{criterion_name}: {path_str} | Д={route.length}, В={route.time}, С={route.cost}"


def main():
    """Основная функция программы."""
    # Парсим входные данные
    optimizer, requests = parse_input_file("input.txt")

    # Обрабатываем запросы и формируем результаты
    results = []

    for start_city, end_city, priorities in requests:
        # Находим оптимальные маршруты по каждому критерию
        optimal_routes = optimizer.find_optimal_routes(start_city, end_city)

        # Выводим оптимальные маршруты
        criterion_names = {
            Criterion.LENGTH: "ДЛИНА",
            Criterion.TIME: "ВРЕМЯ",
            Criterion.COST: "СТОИМОСТЬ",
        }

        for criterion in Criterion:
            route = optimal_routes[criterion]
            if route:
                results.append(format_route_output(criterion_names[criterion], route))
            else:
                results.append(f"{criterion_names[criterion]}: Маршрут не найден")

        # Находим компромиссный маршрут
        compromise_route = optimizer.find_compromise_route(optimal_routes, priorities)
        if compromise_route:
            path_str = " -> ".join(compromise_route.path)
            results.append(
                f"КОМПРОМИСС: {path_str} | Д={compromise_route.length}, В={compromise_route.time}, С={compromise_route.cost}"
            )
        else:
            results.append("КОМПРОМИСС: Маршрут не найден")

        # Добавляем пустую строку между запросами
        results.append("")

    # Записываем результаты в файл
    with open("output.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(results))


if __name__ == "__main__":
    main()
