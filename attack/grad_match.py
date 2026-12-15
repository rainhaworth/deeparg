# gradient matching for arbitrary bitscore gradient vector
import xml.etree.ElementTree as ET
from Bio import SeqIO
import numpy as np
import csv

# lazy solution: map amino acid to arbitrary one of many possible codons
    # TODO: target minimum edit distance
aa_to_codon = {
    'A': 'GCT', 'C': 'TGT', 'D': 'GAT', 'E': 'GAA',
    'F': 'TTT', 'G': 'GGT', 'H': 'CAT', 'I': 'ATT',
    'K': 'AAA', 'L': 'CTT', 'M': 'ATG', 'N': 'AAT',
    'P': 'CCT', 'Q': 'CAA', 'R': 'AGA', 'S': 'AGT',
    'T': 'ACT', 'V': 'GTT', 'W': 'TGG', 'Y': 'TAT'
}

def reverse_compliment(s):
    rev = s[::-1]
    rc_nt = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
    return ''.join(rc_nt[rev[i]] for i in range(len(rev)))

# get id + hits + lambda for single query from XML file
def get_query_data(xml_f, query_id):
    # traverse XML tree
    # to my knowledge there is no O(1) way to access a specific child other than by index
    root = ET.parse(xml_f).getroot()
    queries = root[-1] # hits are grouped by query

    # need to traverse the full tree to find specific id
    query = None
    for q in queries:
        if q[2].text != query_id: continue
        query = q
        break
    assert query is not None
        
    query_id = query[2].text
    query_hits = query[-2] # get actual hit list

    # get bit score formula constants; for some reason they are stored here but constant for each query
    lam = float(query[-1][0][-2].text)

    # get useful data for each hit; stored as list of tuples (id, hsp_data)
    # where hsp_data is a list of tuples (reading frame, start, query seq, hit seq)
    hit_data = []
    for q_hit in query_hits:
        hit_id = q_hit[1].text
        hsps = q_hit[-1]
        
        hsp_data = []
        for hsp in hsps:
            frame = int(hsp[8].text)
            if frame > 0: query_hsp_start = int(hsp[4].text) - 1 # adjust query-from to 0-indexed
            else: query_hsp_start = int(hsp[5].text) - 1 # RC: query-to is the start and we move backwards
            query_seq = hsp[-3].text.upper().replace('*','-') # stop codons should be rare but are treated like gaps
            hit_seq = hsp[-2].text.upper().replace('*','-')
            hsp_data.append((frame, query_hsp_start, query_seq, hit_seq))

        hit_data.append((hit_id, hsp_data))

    return hit_data, lam

def brute_force_match(tgt_grad, xml_f, blosum_f, fasta_f, query_id):
    # read in blosum62 matrix
    b62_raw = []
    with open(blosum_f, 'r') as f:
        for row in csv.reader(f):
            b62_raw.append(row)
    b62_raw[0][-1] = '-' # slight modification since we aren't using a regex
    b62_letters = {e: i for i, e in enumerate(b62_raw[0])} # dict mapping letters to ints
    b62_mat = np.array([[int(e) for e in row] for row in b62_raw[1:]])

    # find query, retrieve relevant data
    hit_data, lam = get_query_data(xml_f, query_id)

    # if no tgt_grad, just try to reduce all bitscores as much as possible
    if tgt_grad is None: tgt_grad = [-6.0] * len(hit_data)

    # map each query position to corresponding letters in query and each hit seq
    # assumption 1: each hit may contain multiple HSPs, but the HSPs within a single hit may not overlap
    # assumption 2: we are using the same reading frame for each hit
        # TODO: we should be able to handle cases where this isn't true, though it is likely to be true
    pos_letters = dict()
    for hit_i, hd in enumerate(hit_data):
        for hsp in hd[1]:
            frame, st, q_seq, h_seq = hsp
            pos = st # track true pos in query sequence
            for i in range(len(q_seq)):
                if q_seq[i] == '-': continue
                if pos not in pos_letters.keys():
                    pos_letters[pos] = (q_seq[i], ['-'] * len(hit_data))
                pos_letters[pos][1][hit_i] = h_seq[i]
                pos += 3 * np.abs(frame) // frame # decrement if frame is negative; i think numpy is so old it doesn't have np.sign

    # compute change in substitution score (vector of length N) for (L, Sigma) possible changes; store as (L, Sigma, N) matrix
    change_vecs = np.zeros((len(pos_letters), len(b62_letters) - 4, len(hit_data)))
    for pos_i, data in enumerate(pos_letters.values()):
        # char -> int
        q_letter, h_letters = data
        q_letter = b62_letters[q_letter]
        h_letters = [b62_letters[x] for x in h_letters]

        # construct the (Sigma, N) matrix of score changes at this position
        new_scores = b62_mat[:, h_letters] # (Sigma, N)
        current_scores = b62_mat[q_letter, h_letters] # (N)
        score_changes = new_scores - current_scores[None,:]

        # trim '-' and ambiguous residues
        change_vecs[pos_i] = score_changes[:-4]

    # convert changes from alignment score to bit score
    change_vecs = change_vecs * lam / np.log(2)

    # get distances to target bitscore grad vector -> find min
        # TODO: normalize if necessary
    change_vec_dists = (change_vecs - np.array(tgt_grad)[None,None,:]) ** 2
    change_vec_dists = change_vec_dists.sum(-1)

    # get best change
    best_change = np.unravel_index(np.argmin(change_vec_dists), change_vec_dists.shape)
    best_pos = list(pos_letters.keys())[best_change[0]]
    best_letter = b62_raw[0][best_change[1]]

    # get original sequence and update
    seq = None
    for record in SeqIO.parse(fasta_f, 'fasta'):
        if query_id in record.description:
            seq = str(record.seq)
            break
    assert seq is not None

    reading_frame = hit_data[0][1][0][0]
    seq_st = best_pos

    new_codon = aa_to_codon[best_letter]

    if reading_frame > 0:
        new_seq = seq[:seq_st] + new_codon + seq[seq_st+3:]
    else:
        new_codon = reverse_compliment(new_codon)
        new_seq = seq[:seq_st-3] + new_codon + seq[seq_st:]

    return new_seq, best_pos, best_letter, pos_letters[best_pos][0], change_vecs[best_change]

if __name__ == '__main__':
    algn_f = '../test/X.align.xml'
    blosum62_f = 'blosum62.csv'
    query_idx = 229
    src_f = '../test/ORFs.fa'
    
    print(brute_force_match(None, algn_f, blosum62_f, src_f, query_idx))