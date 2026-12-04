"""Count exact motif-pair occurrences on both strands of a fixed-length FASTQ library."""
from collections import Counter
import gzip
from pathlib import Path


def positions(text, word):
    i = text.find(word)
    while i >= 0:
        yield i
        i = text.find(word, i + 1)


def profile(path, motifs, length, maximum_gap, min_phred):
    pairs = [tuple(m.upper().split(".")) for m in motifs]
    if (any(len(p) != 2 or any(not x or set(x) - set("ACGT") for x in p) for p in pairs)
            or len(set(pairs)) != len(pairs)):
        raise ValueError("Each --motif must be a distinct LEFT.RIGHT pair of A/C/G/T words")
    if length < 1 or maximum_gap < 0 or any(sum(map(len, p)) + maximum_gap > length for p in pairs):
        raise ValueError("All requested gaps and both motif widths must fit within the read length")
    if not 0 <= min_phred <= 93:
        raise ValueError("Minimum Phred quality must be in [0, 93]")
    opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
    counts, qc = Counter(), dict(records=0, eligible_reads=0, excluded_length=0, excluded_ambiguous=0, excluded_quality=0)
    complement = str.maketrans("ACGT", "TGCA")
    words = {w for p in pairs for w in p}
    with opener(path, "rt", encoding="ascii") as stream:
        for header in stream:
            seq, plus, quality = stream.readline().rstrip("\r\n").upper(), stream.readline(), stream.readline().rstrip("\r\n")
            qc["records"] += 1
            if not header.startswith("@") or not plus.startswith("+") or not seq or len(quality) != len(seq):
                raise ValueError(f"Malformed FASTQ record {qc['records']}")
            if len(seq) != length:
                qc["excluded_length"] += 1
                continue
            if set(seq) - set("ACGT"):
                qc["excluded_ambiguous"] += 1
                continue
            if min_phred and ord(min(quality)) - 33 < min_phred:
                qc["excluded_quality"] += 1
                continue
            qc["eligible_reads"] += 1
            for strand in (seq, seq.translate(complement)[::-1]):
                hits = {w: tuple(positions(strand, w)) for w in words}
                for left, right in pairs:
                    for i in hits[left]:
                        for j in hits[right]:
                            gap = j - i - len(left)
                            if 0 <= gap <= maximum_gap:
                                counts[left, right, gap] += 1
    if not qc["eligible_reads"]:
        raise ValueError(f"No eligible reads after filtering: {qc}")
    output = []
    for left, right in pairs:
        for gap in range(maximum_gap + 1):
            n = counts[left, right, gap]
            places = length - len(left) - len(right) - gap + 1
            opportunities = 2 * qc["eligible_reads"] * places
            output.append(dict(orientation=left + "." + right, gap=gap, count=n, positions=places,
                               oriented_opportunities=opportunities, rate=n / opportunities, **qc))
    return output
