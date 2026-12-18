package pryorfarm

import (
	"context"
	"time"

	"github.com/cbaguilar/svwatergo/internal/database"
	"github.com/cbaguilar/svwatergo/internal/systemservice"
	"github.com/cbaguilar/svwatergo/internal/systemservice/schema"
)

const (
	DefaultTableName = "pryor_farm_plc_values"
)

type PryorFarmDatastore interface {
	SaveState(state *PryorFarmState) error
	GetRange(start, end time.Time) ([]PryorFarmState, error)
	GetRangeSampled(start, end time.Time, sample string, maxPoints int) ([]PryorFarmState, error)
	GetLatest() (PryorFarmState, error)
	Coverage() (systemservice.Coverage, error)
}

type PryorFarmDBStore struct {
	Store *systemservice.SQLStore
}

func NewPryorFarmDBStore(client database.SQLXClient) *PryorFarmDBStore {
	return &PryorFarmDBStore{
		Store: systemservice.NewSQLStore(client, DefaultTableName, schema.InsertColumns(TableDef)),
	}
}

func (s *PryorFarmDBStore) SaveState(st *PryorFarmState) error {
	return s.Store.InsertNamed(st)
}

func (s *PryorFarmDBStore) GetLatest() (PryorFarmState, error) {
	var out PryorFarmState
	if err := s.Store.GetLatest(&out); err != nil {
		return PryorFarmState{}, err
	}
	return out, nil
}

func (s *PryorFarmDBStore) GetLatestContext(ctx context.Context) (PryorFarmState, error) {
	var out PryorFarmState
	if err := s.Store.GetLatestContext(ctx, &out); err != nil {
		return PryorFarmState{}, err
	}
	return out, nil
}

func (s *PryorFarmDBStore) GetRange(start, end time.Time) ([]PryorFarmState, error) {
	var out []PryorFarmState
	if err := s.Store.GetRange(&out, start, end); err != nil {
		return nil, err
	}
	return out, nil
}

func (s *PryorFarmDBStore) GetRangeSampled(start, end time.Time, sample string, maxPoints int) ([]PryorFarmState, error) {
	var out []PryorFarmState
	if err := s.Store.GetRangeSampled(&out, start, end, sample, maxPoints); err != nil {
		return nil, err
	}
	return out, nil
}

func (s *PryorFarmDBStore) Coverage() (systemservice.Coverage, error) {
	return s.Store.Coverage()
}
