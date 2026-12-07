
import json
from pathlib import Path

import folium

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "segment_validation.json"
OUTPUT_FILE = BASE_DIR / "data" / "segment_validation_map.html"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Validation file not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, encoding="utf-8") as file:
        data = json.load(file)

    results = data.get("results", [])

    if not results:
        raise ValueError("No validation results found.")

    # Initial map centered around Bandung
    traffic_map = folium.Map(
        location=[-6.90, 107.60],
        zoom_start=12,
        tiles="OpenStreetMap"
    )

    colors = [
        "red",
        "blue",
        "green",
        "purple",
        "orange",
        "darkred",
        "cadetblue",
        "darkgreen",
    ]

    all_points = []

    for index, segment in enumerate(results):

        name = segment["segment_name"]
        frc = segment.get("frc", "Unknown")
        openlr = segment.get("openlr", "Unavailable")

        requested = segment["requested_point"]

        requested_position = [
            requested["latitude"],
            requested["longitude"],
        ]

        geometry = segment.get("matched_coordinates", [])

        group = folium.FeatureGroup(
            name=f"{name} ({frc})",
            show=True
        )

        color = colors[index % len(colors)]

        # Original requested coordinate
        folium.Marker(
            location=requested_position,
            popup=folium.Popup(
                f"""
                <b>{name}</b><br>
                FRC: {frc}<br>
                OpenLR: {openlr}
                """,
                max_width=300
            ),
            tooltip=f"Requested point: {name}",
            icon=folium.Icon(
                color=color,
                icon="info-sign"
            )
        ).add_to(group)

        all_points.append(requested_position)

        # TomTom matched geometry
        geometry_points = [
            [
                point["latitude"],
                point["longitude"],
            ]
            for point in geometry
        ]

        if geometry_points:
            folium.PolyLine(
                locations=geometry_points,
                color=color,
                weight=4,
                opacity=0.8,
                tooltip=f"{name} | {frc}"
            ).add_to(group)

            all_points.extend(geometry_points)

        group.add_to(traffic_map)

    # Display layer controls
    folium.LayerControl().add_to(traffic_map)

    # Fit map to all returned locations
    if all_points:
        traffic_map.fit_bounds(all_points)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    traffic_map.save(str(OUTPUT_FILE))

    print("Map generated successfully!")
    print("Segments displayed:", len(results))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
