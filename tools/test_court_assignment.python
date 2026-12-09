import pickle
from shapely.geometry import Point, Polygon

# Load saved court polygons
with open("zones.pkl", "rb") as f:
    zones = pickle.load(f)

court_polygons = {
    name: Polygon(vertices)
    for name, vertices in zones.items()
}

# Example point
person_point = Point(1600, 180)

for court_name, polygon in court_polygons.items():

    if polygon.contains(person_point):

        print(f"Person belongs to: {court_name}")