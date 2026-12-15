"""Helper functions for printing."""


def comment(string):
    """Comment a string."""
    return f"""// {string}"""


def writer(fstream, string=""):
    """Write string to file followed by newline."""
    fstream.write(string)
    fstream.write("\n")


# Tables of fitted coefficients are named FIT_TABLE: check_mechanisms tolerates
# last-digit differences in them, which come from numpy/LAPACK rounding
FIT_TABLE = "fit"


def table(fstream, ctype, name, literals, row_comments=None):
    """Write a static constexpr table of literals the caller formatted.

    static: the table is not rebuilt at each call (device code included). With
    row_comments, the literals are split into one row per comment, each row on
    its own line, ending in its comment.
    """
    head = f"static constexpr {ctype} {name}[{len(literals)}] = {{"
    if row_comments is None:
        writer(fstream, head + ", ".join(literals) + "};")
        return
    writer(fstream, head)
    n = len(literals) // len(row_comments)
    for i, row_comment in enumerate(row_comments):
        writer(
            fstream,
            ", ".join(literals[i * n : (i + 1) * n]) + "," + comment(row_comment),
        )
    writer(fstream, "};")


def copy_loop(fstream, n, assignments):
    """Write a loop over i < n of the given assignments."""
    writer(fstream, f"for (int i = 0; i < {n}; ++i) {{")
    for assignment in assignments:
        writer(fstream, assignment)
    writer(fstream, "}")
