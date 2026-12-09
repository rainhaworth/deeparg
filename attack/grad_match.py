# gradient matching for arbitrary bitscore gradient vector
import xml.etree.ElementTree as ET
import numpy as np
import csv

algn_f = '../test/X.align.xml'
blosum62_f = 'blosum62.csv'
query_idx = 1

# read in blosum62 matrix
b62_raw = []
with open(blosum62_f, 'r') as f:
    for row in csv.reader(f):
        b62_raw.append(row)
b62_raw[0][-1] = '-' # slight modification since we aren't using a regex
b62_letters = {e: i for i, e in enumerate(b62_raw[0])} # dict mapping letters to ints
b62_mat = np.array([[int(e) for e in row] for row in b62_raw[1:]])

# traverse XML tree
# to my knowledge there is no O(1) way to access a specific child other than by index
root = ET.parse(algn_f).getroot()
queries = root[-1] # hits are grouped by query
query = queries[query_idx] # for now just look at a single query
query_hits = query[-2] # get actual hit list

# get bit score formula constants; for some reason they are stored here but constant for each query
    # turns out we only need lambda
lam = float(query[-1][0][-2].text)

# get useful data for each hit; stored as list of tuples (id, hsp_data)
# where hsp_data is a list of tuples (score, start, query seq, hit seq)
hit_data = []
for q_hit in query_hits:
    hit_id = q_hit[1].text
    hsps = q_hit[-1]
    
    hsp_data = []
    for hsp in hsps:
        score = int(hsp[2].text)
        query_hsp_start = int(hsp[4].text)
        query_seq = hsp[-3].text.upper()
        hit_seq = hsp[-2].text.upper()
        hsp_data.append((score, query_hsp_start, query_seq, hit_seq))

    hit_data.append((hit_id, hsp_data))


# toy bitscore grad vector
tgt_grad = [10.0] * len(hit_data)


# map each change at each query position to a vector of bit score changes
    # problem 1: many query positions don't matter because they don't correspond to a HSP
    # problem 2: query_seq is allowed to contain arbitrary gaps
# start by just mapping each position in query seq to corresponding hit seq letters
# assumption 1: each hit may contain multiple HSPs, but the HSPs within a single hit may not overlap
# assumption 2: we are using the same reading frame for each hit
pos_letters = dict()
for hit_i, hd in enumerate(hit_data):
    for hsp in hd[1]:
        _, st, q_seq, h_seq = hsp
        pos = st # track true pos in query sequence
        for i in range(len(q_seq)):
            if q_seq[i] == '-': continue
            if pos not in pos_letters.keys():
                pos_letters[pos] = (q_seq[i], ['-'] * len(hit_data))
            pos_letters[pos][1][hit_i] = h_seq[i]
            pos += 1

# if we did a blosum62 lookup, we would have a matrix of size (L, N) for L letters and N hits
    # where each entry in the matrix is a substitution score
# we want the change in substitution score (vector of length N) for (L, Sigma) possible changes
change_vecs = np.zeros((len(pos_letters), len(b62_letters) - 1, len(hit_data)))
for pos_i, data in enumerate(pos_letters.values()):
    # char -> int
    q_letter, h_letters = data
    q_letter = b62_letters[q_letter]
    h_letters = [b62_letters[x] for x in h_letters]

    # construct the (Sigma, N) matrix of score changes at this position
    new_scores = b62_mat[:, h_letters] # (Sigma, N)
    current_scores = b62_mat[q_letter, h_letters] # (N)
    score_changes = new_scores - current_scores[None,:]

    # trim '-', invalid substitution
    change_vecs[pos_i] = score_changes[:-1]

# convert changes from alignment score to bit score
change_vecs = change_vecs * lam / np.math.log(2)

# get distances to target bitscore grad vector -> find min
    # TODO: normalize if necessary
change_vec_dists = (change_vecs - np.array(tgt_grad)[None,None,:]) ** 2
change_vec_dists = change_vec_dists.sum(-1)

# get position of closest change
best_change = np.unravel_index(np.argmin(change_vec_dists), change_vec_dists.shape)
best_pos = pos_letters.keys()[best_change[0]]

print('best change: pos {}, original {}, substitution {}'.format(
    best_pos,
    pos_letters[best_pos][0],
    b62_letters.keys()[best_change[1]]
))
print('bitscore change:', change_vecs[best_change])