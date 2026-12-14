#ifndef PrimaryGeneratorAction_h
#define PrimaryGeneratorAction_h 1

#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4GeneralParticleSource.hh"

// 입자 소스는 매크로의 /gps 명령으로 정의한다:
//   /gps/particle proton, /gps/pos/type Plane (slab 앞면), /gps/ang/type iso
//   /gps/ene/type Arb + /gps/hist/point 로 스펙트럼 히스토그램 입력
//   (spectrum2gps.py 가 band_spectrum.py CSV -> GPS 매크로로 변환)
class PrimaryGeneratorAction : public G4VUserPrimaryGeneratorAction
{
  public:
    PrimaryGeneratorAction();
    void GeneratePrimaries(G4Event* event) override;

  private:
    G4GeneralParticleSource* fGPS;
};

#endif
