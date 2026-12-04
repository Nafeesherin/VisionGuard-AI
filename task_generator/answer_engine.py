import json


def load_scene(file_path):
    """Load warehouse metadata from JSON."""
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def count_objects(scene, object_type):
    """Count objects of a particular type."""
    return sum(1 for obj in scene["objects"] if obj["type"] == object_type)


def get_object(scene, object_id):
    """Find an object using its unique ID."""
    for obj in scene["objects"]:
        if obj["object_id"] == object_id:
            return obj
    return None


def object_footprint(obj):
    """Calculate the object's bounding box from its centre and dimensions."""
    half_width = obj["width"] / 2
    half_height = obj["height"] / 2

    return (
        obj["x"] - half_width,
        obj["y"] - half_height,
        obj["x"] + half_width,
        obj["y"] + half_height,
    )


def classify_worker_zone_relationship(worker, zone):
    """
    Classify the worker's full footprint relative to a safety zone.

    Returns:
        fully_inside
        partially_inside
        outside
    """
    worker_left, worker_top, worker_right, worker_bottom = object_footprint(worker)

    zone_left = zone["x1"]
    zone_top = zone["y1"]
    zone_right = zone["x2"]
    zone_bottom = zone["y2"]

    fully_inside = (
        worker_left >= zone_left
        and worker_top >= zone_top
        and worker_right <= zone_right
        and worker_bottom <= zone_bottom
    )

    if fully_inside:
        return "fully_inside"

    overlaps = (
        worker_left < zone_right
        and worker_right > zone_left
        and worker_top < zone_bottom
        and worker_bottom > zone_top
    )

    if overlaps:
        return "partially_inside"

    return "outside"


def get_worker_zone_status(scene):
    """Classify every worker relative to every safety zone."""
    results = []

    workers = [obj for obj in scene["objects"] if obj["type"] == "worker"]

    for worker in workers:
        for zone in scene["safety_zones"]:
            results.append(
                {
                    "worker_id": worker["object_id"],
                    "zone_id": zone["zone_id"],
                    "relationship": classify_worker_zone_relationship(worker, zone),
                }
            )

    return results


if __name__ == "__main__":
    scene = load_scene("image-generator/scene_metadata_v2/warehouse_004.json")

    print("Image ID:", scene["image_id"])

    print("\nObject counts:")
    for object_type in ["worker", "forklift", "pallet", "rack"]:
        print(object_type.capitalize() + ":", count_objects(scene, object_type))

    print("\nWorker safety-zone relationships:")
    for result in get_worker_zone_status(scene):
        print(result)
