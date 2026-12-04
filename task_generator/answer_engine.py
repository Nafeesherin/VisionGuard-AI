
import json


def load_scene(file_path):
    """Load warehouse metadata from JSON."""

    with open(file_path, "r") as file:
        scene = json.load(file)

    return scene


def count_objects(scene, object_type):
    """Count objects of a particular type."""

    count = 0

    for obj in scene["objects"]:
        if obj["type"] == object_type:
            count += 1

    return count


def get_object(scene, object_id):
    """Find an object using its unique ID."""

    for obj in scene["objects"]:
        if obj["object_id"] == object_id:
            return obj

    return None


def is_inside_zone(obj, zone):
    """Check whether an object's centre is inside a safety zone."""

    x = obj["x"]
    y = obj["y"]

    return (
        zone["x1"] <= x <= zone["x2"]
        and zone["y1"] <= y <= zone["y2"]
    )


def get_worker_zone_status(scene):
    """Find which safety zones contain each worker."""

    results = []

    workers = [
        obj for obj in scene["objects"]
        if obj["type"] == "worker"
    ]

    for worker in workers:

        for zone in scene["safety_zones"]:

            results.append({
                "worker_id": worker["object_id"],
                "zone_id": zone["zone_id"],
                "inside": is_inside_zone(worker, zone)
            })

    return results


# Test the answer engine
if __name__ == "__main__":

    scene = load_scene("data/metadata/warehouse_001.json")

    print("Image ID:", scene["image_id"])

    print("\nObject counts:")

    for object_type in ["worker", "forklift", "pallet", "rack"]:
        print(
            object_type.capitalize() + ":",
            count_objects(scene, object_type)
        )

    print("\nWorker safety-zone status:")

    for result in get_worker_zone_status(scene):
        print(result)
