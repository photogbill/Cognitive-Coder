from route import route

WAYPOINTS = [(0, 0), (0, 5), (4, 5), (0, 5)]

if __name__ == "__main__":
    for line in route(WAYPOINTS):
        print(line)
