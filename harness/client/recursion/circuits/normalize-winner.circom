include "hash/blake3/linearhash.circom";

// Winner recurser program order: embed, layer, winner-range.
template NormalizePublics() {
    signal input publics[ZISK_PUBLICS()];
    signal input programIndex;
    signal output recurser_publics[ZISK_PUBLICS()];

    for (var i = 8; i < ZISK_PUBLICS(); i++) {
        publics[i] === 0;
    }
    component h = LinearHash(9, 2, 1);
    h.in[0][0] <== programIndex;
    for (var i = 0; i < 8; i++) {
        h.in[1 + i][0] <== publics[i];
    }
    recurser_publics[0] <== 1;
    for (var k = 0; k < 4; k++) {
        recurser_publics[1 + k] <== h.out[k];
    }
    for (var i = 5; i < ZISK_PUBLICS(); i++) {
        recurser_publics[i] <== 0;
    }
}
