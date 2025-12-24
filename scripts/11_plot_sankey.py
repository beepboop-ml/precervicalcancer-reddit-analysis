import pandas as pd
import plotly.graph_objects as go

DATA = "posts_gold_topics_for_sentiment.csv"
OUT_HTML = "sankey_bertopic_to_gold_cb_friendly.html"

MIN_FLOW = 25  # Hide links with <25 docs; set to 1 if wish to show all
LINK_ALPHA = 0.35  # Transparency for links

def hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

def main():
    df = pd.read_csv(DATA)
    df["topic_id"] = df["topic_id"].astype(int)
    df["gold_topic_id"] = df["gold_topic_id"].astype(int)

    flows = (
        df.groupby(["topic_id", "gold_topic_id"])
          .size()
          .reset_index(name="count")
    )
    flows = flows[flows["count"] >= MIN_FLOW].copy()

    left_topics = sorted(df["topic_id"].unique())
    right_topics = sorted(df["gold_topic_id"].unique())
    all_topics = sorted(set(left_topics) | set(right_topics))

    # Colour-blind friendly palette
    palette_11 = [
        "#000000",  # black
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
        "#009E73",  # bluish green
        "#F0E442",  # yellow
        "#0072B2",  # blue
        "#D55E00",  # vermillion
        "#CC79A7",  # reddish purple
        "#999999",  # grey (extension)
        "#1B9E77",  # teal-green (extension)
        "#7570B3",  # purple-blue (extension)
    ]

    # Map each topic to one of 11 colours
    colour_map = {t: palette_11[i % 11] for i, t in enumerate(all_topics)}

    # Blank labels (Edit in later)
    labels = ([""] * len(left_topics)) + ([""] * len(right_topics))

    # Node colours: same topic => same colour on both sides
    node_colours = [colour_map[t] for t in left_topics] + [colour_map[t] for t in right_topics]

    # Index mapping
    left_map = {t: i for i, t in enumerate(left_topics)}
    right_map = {t: i + len(left_topics) for i, t in enumerate(right_topics)}

    sources = flows["topic_id"].map(left_map).tolist()
    targets = flows["gold_topic_id"].map(right_map).tolist()
    values = flows["count"].tolist()

    # Link colours: colour by source topic with transparency
    link_colours = [hex_to_rgba(colour_map[t], LINK_ALPHA) for t in flows["topic_id"].tolist()]

    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=15,
                thickness=18,
                line=dict(width=0.4, color="rgba(0,0,0,0.35)"),
                label=labels,
                color=node_colours,
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values,
                color=link_colours,
            ),
        )
    )

    fig.update_layout(
        title_text=f"Topic Flow: BERTopic → Manual Gold (links ≥ {MIN_FLOW})",
        font_size=12,
    )

    fig.write_html(OUT_HTML)
    print(f"Saved {OUT_HTML}")


if __name__ == "__main__":
    main()
