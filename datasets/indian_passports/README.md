# Indian passport fixtures

The `positive` and `dummy` folders contain ten synthetic passport test images each.
Every image is visibly marked as a specimen and is not a government document.

- `positive`: synthetic TD3 MRZ lines with valid ICAO check digits. These should
  pass PRISM's passport structure and field checks.
- `dummy`: the same kind of synthetic specimen with a corrupted MRZ check digit.
  These should fail passport validation.

Passing the positive MRZ checks tests the software path only. It does not mean
the fixture is genuine, valid for travel, or proof of identity. The images share
the specimen template and portrait, so use them for functional checks rather
than model training or accuracy claims.
